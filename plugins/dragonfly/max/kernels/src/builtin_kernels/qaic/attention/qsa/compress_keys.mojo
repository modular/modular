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
"""HVX implementation of paged QSA index-key compression.

The DMA thread stages a wave of raw keys into a three-entry VTCM ring. Each
HVX thread owns one block in the wave, so pooling, RMS normalization, and RoPE
stay local to that thread and need no reduction barrier between compute
threads. A block that straddles a page is submitted as two ordered DMA
regions.

RMSNorm scales by `1 + gamma`, the weight contract of the GPU reference
(`qsa.compress_keys`).
"""

from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import _syncht, sync_hvx_and_dma_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    dma_thread_id,
    is_hvx,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
)
from qaic_max.vtcm import VTCMAllocator

from std.collections import Array
from std.math import ceildiv, max, min, rsqrt
from std.memory import bitcast
from std.os import abort
from std.sys import simd_width_of, size_of

from ...rope_split_store import has_rope_base, mxint8_block
from ..fa_decode_hvx_ragged_paged_quantised import _int8_to_f16_mxblock
from ...glm53.layer_trace import (
    ST_QL_CK_COMPUTE,
    ST_QL_CK_DRAIN,
    ST_QL_CK_FIRST,
    ST_QL_CK_GAMMA,
    ST_QL_CK_MEAN,
    ST_QL_CK_NORM,
    glm53_stamp,
)
from ...utils import DRAGONFLY_NUM_CORES, fmac_sf_hf, splat_word_hf
from qaic_max.dma import DMAOps
from ...kv_cache.deferred import (
    KV_PAGE_MAP_MAX_GRANULES,
    KV_MAP_GRANULE_BUDGET,
    KV_MAP_GRANULE_BYTES,
    KV_PAGE_MAP_WINDOW_BYTES,
    KVCacheArg,
    KVPageMap,
    NoPageMap,
    PageMap,
    check_page_map_in_flight,
)
from ...kv_cache.row_map import RowRunMap
from qaic_max.mapping import DeferredBuffer
from ...state_space.deferred_state import deferred_pool


comptime QSA_VECTOR_WIDTH: Int = simd_width_of[
    DType.float16, target=default_qaic_accelerator()
]()
comptime QSA_RING_STAGES: Int = 3
comptime QSA_NUM_HVX_THREADS: Int = num_hvx_threads()
comptime QSA_POOL_MAP_BLOCKS: Int = 512
"""Pooled blocks a lane maps at once when a deferred pool row is written."""
comptime QSA_DMA_THREAD: UInt32 = UInt32(dma_thread_id())


@inline(.always)
def _qsa_valid_blocks[
    ratio: Int
](
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    batch: Int,
    max_blocks: Int,
) -> Int:
    """Returns the complete blocks sequence `batch` holds, capped at its
    `max_blocks` output rows."""
    return max(
        0, min(Int(key_counts.unsafe_offset(batch)[]) // ratio, max_blocks)
    )


@inline(.always)
def _qsa_first_block[
    ratio: Int, INCREMENTAL: Bool
](
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    max_blocks: Int,
) -> Int:
    """Returns the first block sequence `batch` compresses: 0, or with
    `INCREMENTAL` the first block this forward completes (the ones before
    it were complete when the forward started and are already pooled)."""
    comptime if INCREMENTAL:
        return min(
            Int(cache_lengths.unsafe_offset(batch)[]) // ratio,
            _qsa_valid_blocks[ratio](key_counts, batch, max_blocks),
        )
    else:
        return 0


@inline(.always)
def _qsa_span_blocks[
    ratio: Int, INCREMENTAL: Bool
](
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    max_blocks: Int,
) -> Int:
    """Returns how many blocks sequence `batch` compresses."""
    return _qsa_valid_blocks[ratio](
        key_counts, batch, max_blocks
    ) - _qsa_first_block[ratio, INCREMENTAL](
        key_counts, cache_lengths, batch, max_blocks
    )


@inline(.always)
def _qsa_advance[
    ratio: Int, INCREMENTAL: Bool
](
    mut batch: Int,
    mut block: Int,
    count: Int,
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    max_blocks: Int,
):
    """Moves the cursor `(batch, block)` forward by `count` blocks to
    compress, skipping each sequence's padding rows. `block` counts from the
    sequence's first block to compress (`_qsa_first_block`)."""
    var remaining = count
    while batch < batch_size:
        var live = _qsa_span_blocks[ratio, INCREMENTAL](
            key_counts, cache_lengths, batch, max_blocks
        )
        if block + remaining < live:
            block += remaining
            return
        remaining -= live - block
        batch += 1
        block = 0


@inline(.always)
def _qsa_out_row[
    POOLED: Bool
](out_rows: Pointer[UInt32, MutUnsafeAnyOrigin], batch: Int) -> Int:
    """Returns the output row of sequence `batch`: its pool row, or itself."""
    comptime if POOLED:
        return Int(out_rows.unsafe_offset(batch)[])
    else:
        return batch


@inline(.always)
def _qsa_cache_row[
    dtype: DType,
](
    kv_blocks: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    token: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    head_dim: Int,
) -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
    var logical_page = token // page_size
    var page_offset = token - logical_page * page_size
    var physical_page = Int(
        kv_lookup_table.unsafe_offset(batch * lut_stride + logical_page)[]
    )
    var row = physical_page
    row = row * 2
    row = row * num_layers + layer_idx
    row = row * page_size + page_offset
    row = row * head_dim
    return kv_blocks.unsafe_offset(row)


@inline(.always)
def _qsa_cache_row_i8(
    kv_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    token: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    head_dim: Int,
) -> Pointer[Int8, MutUnsafeAnyOrigin]:
    """`_qsa_cache_row` for the one-plane int8 cache."""
    var logical_page = token // page_size
    var page_offset = token - logical_page * page_size
    var physical_page = Int(
        kv_lookup_table.unsafe_offset(batch * lut_stride + logical_page)[]
    )
    var row = (physical_page * num_layers + layer_idx) * page_size + page_offset
    return kv_blocks.unsafe_offset(row * head_dim)


@inline(.always)
def _qsa_scale_row(
    scales: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    token: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    nblk: Int,
) -> Pointer[Float16, MutUnsafeAnyOrigin]:
    """The `nblk` fp16 scales of a token's int8 key, on the key's page id."""
    var logical_page = token // page_size
    var page_offset = token - logical_page * page_size
    var physical_page = Int(
        kv_lookup_table.unsafe_offset(batch * lut_stride + logical_page)[]
    )
    var row = (physical_page * num_layers + layer_idx) * page_size + page_offset
    return scales.unsafe_offset(row * nblk)


comptime QSA_SCALE_SLOT_BYTES: Int = 128
"""One lane's scale rows of a block in VTCM: a vector, which the dequant loads
whole."""

comptime QSA_CODES_MAP_SLOTS: Int = 4 * QSA_NUM_HVX_THREADS + 1
"""The raw-key page-map slots: two ring waves touch at most two pages per
lane (a block may straddle a page); one slot more keeps the LRU victim a
page whose DMA has been waited."""

comptime QSA_SCALES_MAP_SLOTS: Int = 2 * QSA_NUM_HVX_THREADS + 1
"""The scales pool's page-map slots: one page per block (a block never
straddles a page), two ring waves in flight, one past that bound."""


def qsa_compress_map_granules[
    kv_map_budget_bytes: Int = KV_PAGE_MAP_WINDOW_BYTES,
    POOL_DEFERRED: Bool = False,
]() -> Int:
    """Returns the granules the deferred compressor holds on one core at once:
    the DMA thread's page maps and a two-granule pool window per HVX lane."""
    comptime pool = 2 * QSA_NUM_HVX_THREADS if POOL_DEFERRED else 0
    return kv_map_budget_bytes // KV_MAP_GRANULE_BYTES + pool


# AI200 check: 8 HVX threads give 33 codes slots, 66 granules at two a window,
# past KV_PAGE_MAP_MAX_GRANULES, so the deferred compressor fails to compile
# there; AI100's 17 slots fit.
comptime QSA_DEFERRED_KV_FITS: Bool = (
    2 * QSA_CODES_MAP_SLOTS <= KV_PAGE_MAP_MAX_GRANULES
)
"""Whether the deferred compressor's codes map can hold its DMAs in flight on
this target."""

comptime QsaCodesArg[dtype: DType, deferred_kv: Bool, codes_dtype: DType] = (
    DeferredBuffer[codes_dtype] if deferred_kv else Pointer[
        Scalar[dtype], MutUnsafeAnyOrigin
    ]
)
"""The raw index-key pool as the compressor's argument: its fp16-typed
pointer, or in deferred mode the `DeferredBuffer` covering it, typed by the
codes' own element size (int8 on the one-plane cache)."""


@inline(.always)
def _qsa_row_source[
    dtype: DType,
](
    kv_blocks: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    token: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    head_dim: Int,
    i8: Bool,
) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
    """The cache row of `token` as bytes: the int8 cache's with `i8`."""
    if i8:
        return _qsa_cache_row_i8(
            kv_blocks.unsafe_bitcast[Int8](),
            kv_lookup_table,
            batch,
            token,
            page_size,
            lut_stride,
            num_layers,
            layer_idx,
            head_dim,
        ).unsafe_bitcast[UInt8]()
    return _qsa_cache_row[dtype](
        kv_blocks,
        kv_lookup_table,
        batch,
        token,
        page_size,
        lut_stride,
        num_layers,
        layer_idx,
        head_dim,
    ).unsafe_bitcast[UInt8]()


@inline(.always)
def _qsa_deferred_row_src[
    MapT: PageMap
](
    page_map: Pointer[MapT, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    batch: Int,
    token: Int,
    layer_idx: Int,
    page_size: Int,
    lut_stride: Int,
    row_bytes: Int,
) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
    """The cache row of `token` from the deferred-mapped page holding it.

    `_qsa_row_source`'s deferred-KV counterpart: the page map supplies the
    page's VA and the in-page offset carries the layer and token rows. The
    run the map extends stops at the sequence's live pages, so it never
    reads lookup-table entries the step has not filled.
    """
    var logical_page, page_offset = divmod(token, page_size)
    var lut_row = kv_lookup_table.unsafe_offset(batch * lut_stride)
    var physical_page = Int(lut_row.unsafe_offset(logical_page)[])
    var live_pages = ceildiv(Int(key_counts.unsafe_offset(batch)[]), page_size)
    var page_va = page_map[].address(
        physical_page, lut_row, logical_page, live_pages
    )
    var in_page = (layer_idx * page_size + page_offset) * row_bytes
    return Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=page_va + in_page
    )


def _qsa_submit_wave[
    dtype: DType,
    freq_dtype: DType,
    head_dim: Int,
    rotary_dim: Int,
    ratio: Int,
    INCREMENTAL: Bool,
    deferred_kv: Bool = False,
    codes_dtype: DType = DType.float16,
    CodesMapT: PageMap = NoPageMap,
    ScalesMapT: PageMap = NoPageMap,
](
    raw_ring: Pointer[UInt8, MutUnsafeAnyOrigin],
    freq_ring: Pointer[UInt8, MutUnsafeAnyOrigin],
    mut raw_handles: Array[UInt32, QSA_RING_STAGES * QSA_NUM_HVX_THREADS],
    mut freq_handles: Array[UInt32, QSA_RING_STAGES * QSA_NUM_HVX_THREADS],
    stage: Int,
    lanes: Int,
    mut batch: Int,
    mut block: Int,
    batch_size: Int,
    max_blocks: Int,
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: QsaCodesArg[dtype, deferred_kv, codes_dtype],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    freqs_cis: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    thread_id: UInt32,
    rope_base: Pointer[Int32, MutUnsafeAnyOrigin],
    i8: Bool,
    idx_scales: KVCacheArg[DType.float16, deferred_kv],
    scale_ring: Pointer[UInt8, MutUnsafeAnyOrigin],
    mut scale_handles: Array[UInt32, QSA_RING_STAGES * QSA_NUM_HVX_THREADS],
    # The DMA thread's page maps; zero-size `NoPageMap`s in pointer mode.
    codes_map: Pointer[CodesMapT, MutUnsafeAnyOrigin],
    scales_map: Pointer[ScalesMapT, MutUnsafeAnyOrigin],
):
    """Submits the raw keys and frequency rows of the `lanes` blocks to
    compress starting at the cursor `(batch, block)`, and advances the cursor
    past them. Runs on the DMA thread only."""
    comptime elem_bytes = size_of[Scalar[dtype]]()
    comptime freq_bytes = size_of[Scalar[freq_dtype]]()
    comptime block_bytes = ratio * head_dim * elem_bytes
    comptime wave_bytes = QSA_NUM_HVX_THREADS * block_bytes
    comptime freq_row_bytes = rotary_dim * freq_bytes
    comptime freq_wave_bytes = QSA_NUM_HVX_THREADS * freq_row_bytes
    comptime nblk = head_dim // mxint8_block[head_dim]()

    var row_bytes = head_dim * elem_bytes
    if i8:
        row_bytes = head_dim
    var raw_stage = raw_ring.unsafe_offset(stage * wave_bytes)
    var freq_stage = freq_ring.unsafe_offset(stage * freq_wave_bytes)

    for lane in range(lanes):
        var handle_idx = stage * QSA_NUM_HVX_THREADS + lane
        var first_token = (
            _qsa_first_block[ratio, INCREMENTAL](
                key_counts, cache_lengths, batch, max_blocks
            )
            + block
        ) * ratio
        var first_page_offset = first_token % page_size
        var first_rows = page_size - first_page_offset
        if first_rows > ratio:
            first_rows = ratio
        var second_rows = ratio - first_rows

        var src0: Pointer[UInt8, MutUnsafeAnyOrigin]
        comptime if deferred_kv:
            src0 = _qsa_deferred_row_src(
                codes_map,
                kv_lookup_table,
                key_counts,
                batch,
                first_token,
                layer_idx,
                page_size,
                lut_stride,
                row_bytes,
            )
        else:
            src0 = _qsa_row_source[dtype](
                kv_blocks,
                kv_lookup_table,
                batch,
                first_token,
                page_size,
                lut_stride,
                num_layers,
                layer_idx,
                head_dim,
                i8,
            )
        var dst0 = raw_stage.unsafe_offset(lane * block_bytes)

        if second_rows == 0:
            raw_handles[handle_idx] = DMAOps.submit_2d_region(
                thread_id,
                src0,
                dst0,
                UInt32(first_rows),
                UInt32(row_bytes),
                UInt32(row_bytes),
                UInt32(row_bytes),
                True,
                False,
                0,
            )
        else:
            var first_handle = DMAOps.submit_2d_region(
                thread_id,
                src0,
                dst0,
                UInt32(first_rows),
                UInt32(row_bytes),
                UInt32(row_bytes),
                UInt32(row_bytes),
                False,
                True,
                0,
            )
            _ = first_handle

            var second_token = first_token + first_rows
            var src1: Pointer[UInt8, MutUnsafeAnyOrigin]
            comptime if deferred_kv:
                src1 = _qsa_deferred_row_src(
                    codes_map,
                    kv_lookup_table,
                    key_counts,
                    batch,
                    second_token,
                    layer_idx,
                    page_size,
                    lut_stride,
                    row_bytes,
                )
            else:
                src1 = _qsa_row_source[dtype](
                    kv_blocks,
                    kv_lookup_table,
                    batch,
                    second_token,
                    page_size,
                    lut_stride,
                    num_layers,
                    layer_idx,
                    head_dim,
                    i8,
                )
            raw_handles[handle_idx] = DMAOps.submit_2d_region(
                thread_id,
                src1,
                dst0.unsafe_offset(first_rows * row_bytes),
                UInt32(second_rows),
                UInt32(row_bytes),
                UInt32(row_bytes),
                UInt32(row_bytes),
                True,
                True,
                0,
            )
        if i8:
            # A block never straddles a page (`page_size % ratio == 0`), so
            # its scale rows are one contiguous run.
            var scale_src: Pointer[Float16, MutUnsafeAnyOrigin]
            comptime if deferred_kv:
                scale_src = _qsa_deferred_row_src(
                    scales_map,
                    kv_lookup_table,
                    key_counts,
                    batch,
                    first_token,
                    layer_idx,
                    page_size,
                    lut_stride,
                    nblk * 2,
                ).unsafe_bitcast[Float16]()
            else:
                scale_src = _qsa_scale_row(
                    idx_scales,
                    kv_lookup_table,
                    batch,
                    first_token,
                    page_size,
                    lut_stride,
                    num_layers,
                    layer_idx,
                    nblk,
                )
            scale_handles[handle_idx] = DMAOps.submit_linear(
                thread_id,
                scale_src.unsafe_bitcast[UInt8](),
                UInt32(ratio * nblk * 2),
                scale_ring.unsafe_offset(handle_idx * QSA_SCALE_SLOT_BYTES),
                True,
                0,
            )

        var position = first_token
        if has_rope_base(rope_base):
            position += Int(rope_base.unsafe_load(batch))
        var freq_src = freqs_cis.unsafe_offset(position * rotary_dim)
        freq_handles[handle_idx] = DMAOps.submit_linear(
            thread_id,
            freq_src.unsafe_bitcast[UInt8](),
            UInt32(freq_row_bytes),
            freq_stage.unsafe_offset(lane * freq_row_bytes),
            True,
            0,
        )
        _qsa_advance[ratio, INCREMENTAL](
            batch, block, 1, key_counts, cache_lengths, batch_size, max_blocks
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _qsa_compress_block[
    dtype: DType,
    freq_dtype: DType,
    head_dim: Int,
    rotary_dim: Int,
    ratio: Int,
](
    raw_stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    freq_stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output_key: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    eps: Float32,
):
    comptime assert dtype == .float16, "QSA compression requires fp16"
    comptime assert (
        head_dim % QSA_VECTOR_WIDTH == 0
    ), "QSA compression pools whole fp16 vectors"
    comptime assert (
        rotary_dim > 0 and rotary_dim % 2 == 0 and rotary_dim <= head_dim
    ), "rotary_dim must be even and within head_dim"
    comptime HALF = rotary_dim // 2
    comptime NUM_VECS = head_dim // QSA_VECTOR_WIDTH
    comptime HALF_VECTOR = QSA_VECTOR_WIDTH // 2

    var raw = raw_stage.unsafe_bitcast[Scalar[dtype]]()
    var freq = freq_stage.unsafe_bitcast[Scalar[freq_dtype]]()
    var pooled = Array[SIMD[dtype, QSA_VECTOR_WIDTH], NUM_VECS](
        fill=SIMD[dtype, QSA_VECTOR_WIDTH](0)
    )
    var normalized = Array[SIMD[dtype, QSA_VECTOR_WIDTH], NUM_VECS](
        fill=SIMD[dtype, QSA_VECTOR_WIDTH](0)
    )

    var sumsq = Float32(0)
    comptime for vec_idx in range(NUM_VECS):
        var sum = SIMD[.float32, QSA_VECTOR_WIDTH](0)
        # Two fp16 1.0 halves (0x3C00) per word: multiplying by ones turns
        # the widening `fmac_sf_hf` into a plain fp32 running sum.
        var one = bitcast[dtype, QSA_VECTOR_WIDTH](
            splat_word_hf(Int32(0x3C003C00))
        )
        comptime for token in range(ratio):
            var raw_vec = raw.unsafe_load[width=QSA_VECTOR_WIDTH](
                token * head_dim + vec_idx * QSA_VECTOR_WIDTH
            )
            sum = fmac_sf_hf[dtype, QSA_VECTOR_WIDTH](sum, raw_vec, one)
        # `fmac_sf_hf` leaves channel c at lane `(c >> 1) + (c & 1) * W / 2`
        # (W = QSA_VECTOR_WIDTH); restore natural order for the elementwise
        # stages. The square reduction below is order-agnostic.
        var natural_sum = rebind[SIMD[.float32, QSA_VECTOR_WIDTH]](
            sum.slice[HALF_VECTOR, offset=0]().interleave(
                sum.slice[HALF_VECTOR, offset=HALF_VECTOR]()
            )
        )
        # A power-of-two ratio divides exactly by multiplying; the lane-wise
        # fp32 divide is a libcall per lane on this target.
        comptime if ratio & (ratio - 1) == 0:
            var mean_f32 = natural_sum * SIMD[.float32, QSA_VECTOR_WIDTH](
                Float32(1) / Float32(ratio)
            )
            pooled[vec_idx] = mean_f32.cast[dtype]()
        else:
            pooled[vec_idx] = (natural_sum / Float32(ratio)).cast[dtype]()
        var mean = pooled[vec_idx]
        var squares = SIMD[.float32, QSA_VECTOR_WIDTH](0)
        squares = fmac_sf_hf[width=QSA_VECTOR_WIDTH](squares, mean, mean)
        sumsq += squares.reduce_add()

    glm53_stamp(ST_QL_CK_MEAN)
    var inv_rms = rsqrt(sumsq / Float32(head_dim) + eps)
    comptime for vec_idx in range(NUM_VECS):
        var g = gamma.unsafe_load[width=QSA_VECTOR_WIDTH](
            vec_idx * QSA_VECTOR_WIDTH
        ).cast[.float32]()
        normalized[vec_idx] = (
            pooled[vec_idx].cast[.float32]()
            * SIMD[.float32, QSA_VECTOR_WIDTH](inv_rms)
            * (g + SIMD[.float32, QSA_VECTOR_WIDTH](1))
        ).cast[dtype]()

    glm53_stamp(ST_QL_CK_NORM)
    # NeoX rotate-half over the first `rotary_dim` channels.
    comptime if rotary_dim == QSA_VECTOR_WIDTH:
        comptime Q = QSA_VECTOR_WIDTH // 2
        var cs0 = freq.unsafe_load[width=Q](0).deinterleave()
        var cs1 = freq.unsafe_load[width=Q](Q).deinterleave()
        var cos = rebind[SIMD[freq_dtype, Q]](cs0[0].join(cs1[0])).cast[
            .float32
        ]()
        var sin = rebind[SIMD[freq_dtype, Q]](cs0[1].join(cs1[1])).cast[
            .float32
        ]()
        var n = normalized[0].cast[.float32]()
        var x1 = rebind[SIMD[.float32, Q]](n.slice[Q, offset=0]())
        var x2 = rebind[SIMD[.float32, Q]](n.slice[Q, offset=Q]())
        var r1 = x1 * cos - x2 * sin
        var r2 = x2 * cos + x1 * sin
        output_key.unsafe_store[width=QSA_VECTOR_WIDTH](
            0,
            rebind[SIMD[.float32, QSA_VECTOR_WIDTH]](r1.join(r2)).cast[dtype](),
        )
        comptime for vec_idx in range(1, NUM_VECS):
            output_key.unsafe_store[width=QSA_VECTOR_WIDTH](
                vec_idx * QSA_VECTOR_WIDTH, normalized[vec_idx]
            )
        glm53_stamp(ST_QL_CK_COMPUTE)
        return

    comptime for vec_idx in range(NUM_VECS):
        var out = normalized[vec_idx].cast[.float32]()
        comptime for lane in range(QSA_VECTOR_WIDTH):
            var channel = vec_idx * QSA_VECTOR_WIDTH + lane
            if channel < rotary_dim:
                var partner = (
                    channel + HALF if channel < HALF else channel - HALF
                )
                var partner_vec = partner // QSA_VECTOR_WIDTH
                var partner_lane = partner % QSA_VECTOR_WIDTH
                var frequency = channel % HALF
                # Widen from `freq_dtype` directly so an fp32 table keeps
                # its precision.
                var cos = Float32(freq.unsafe_offset(2 * frequency)[])
                var sin = Float32(freq.unsafe_offset(2 * frequency + 1)[])
                var sign = Float32(-1) if channel < HALF else Float32(1)
                out[lane] = Float32(normalized[vec_idx][lane]) * cos + sign * (
                    Float32(normalized[partner_vec][partner_lane]) * sin
                )
        output_key.unsafe_store[width=QSA_VECTOR_WIDTH](
            vec_idx * QSA_VECTOR_WIDTH, out.cast[dtype]()
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _qsa_compute_block[
    dtype: DType,
    freq_dtype: DType,
    head_dim: Int,
    rotary_dim: Int,
    ratio: Int,
](
    raw_stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    freq_stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    block_keys: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    flat_block: Int,
    eps: Float32,
):
    _qsa_compress_block[
        dtype,
        freq_dtype,
        head_dim,
        rotary_dim,
        ratio,
    ](
        raw_stage,
        freq_stage,
        gamma,
        block_keys.unsafe_offset(flat_block * head_dim),
        eps,
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _qsa_compute_block_i8[
    dtype: DType,
    freq_dtype: DType,
    head_dim: Int,
    rotary_dim: Int,
    ratio: Int,
](
    raw_stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    scale_stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    deq_stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    freq_stage: Pointer[UInt8, MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    block_keys: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    flat_block: Int,
    eps: Float32,
):
    """`_qsa_compute_block` on a block of int8 codes: widens its `ratio` rows
    to fp16 (code times the row's scale) at `deq_stage`, then pools them."""
    _int8_to_f16_mxblock[head_dim, mxint8_block[head_dim]()](
        deq_stage.unsafe_bitcast[Float16](),
        raw_stage,
        scale_stage.unsafe_bitcast[Float16](),
        ratio,
    )
    _qsa_compute_block[dtype, freq_dtype, head_dim, rotary_dim, ratio](
        deq_stage, freq_stage, gamma, block_keys, flat_block, eps
    )


@inline(.always)
def _qsa_compress_keys_impl[
    dtype: DType,
    freq_dtype: DType,
    head_dim: Int,
    rotary_dim: Int,
    ratio: Int,
    num_cores: Int,
    POOLED: Bool,
    INCREMENTAL: Bool,
    deferred_kv: Bool = False,
    codes_dtype: DType = DType.float16,
    # Per-core bytes of mapping granules the deferred page maps share. The int8
    # cache splits it between the codes and scales maps; the fp16 cache's empty
    # scales map takes none.
    kv_map_budget_bytes: Int = KV_PAGE_MAP_WINDOW_BYTES,
    POOL_DEFERRED: Bool = False,
](
    block_keys: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs_cis: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: QsaCodesArg[dtype, deferred_kv, codes_dtype],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    max_blocks: Int,
    row_stride: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    eps: Float32,
    rope_base: Pointer[Int32, MutUnsafeAnyOrigin],
    idx_scales: KVCacheArg[DType.float16, deferred_kv],
    i8: Bool,
    pool_elems: Int = 0,
):
    """Compresses blocks `[first, valid)` of each sequence into its output row.
    With `deferred_kv` the DMA thread maps the raw-key (and scales) pages via a
    `KVPageMap`; with `POOL_DEFERRED` each HVX lane maps the pool run it writes.
    """
    comptime assert dtype == .float16, "QSA compression requires fp16"
    comptime assert (
        head_dim % QSA_VECTOR_WIDTH == 0
    ), "QSA compression pools whole fp16 vectors"
    comptime assert (
        rotary_dim > 0 and rotary_dim % 2 == 0 and rotary_dim <= head_dim
    ), "rotary_dim must be even and within head_dim"
    comptime assert ratio > 0, "the compression ratio must be positive"
    comptime assert num_cores > 0, "compression needs at least one core"
    comptime if deferred_kv:
        comptime assert (
            codes_dtype == .float16 or codes_dtype == .int8
        ), "the deferred compressor takes an fp16 or int8 codes pool"
        if i8 != (codes_dtype == .int8):
            abort(
                "qsa compress: deferred KV needs codes_dtype to match the i8"
                " flag"
            )

    # Every thread builds the page maps (the init only zeroes them), but only
    # the DMA thread forms cache addresses, so only its maps are read and
    # released. Pointer mode holds zero-size `NoPageMap`s.
    comptime nblk = head_dim // mxint8_block[head_dim]()
    var codes_page_elems = (
        num_layers * page_size * head_dim * (2 if codes_dtype == dtype else 1)
    )
    var scales_page_elems = num_layers * page_size * nblk
    comptime I8_CODES = codes_dtype == DType.int8
    comptime map_granules = kv_map_budget_bytes // KV_MAP_GRANULE_BYTES
    comptime scales_granules = map_granules // 3 if I8_CODES else 0
    comptime codes_granules = map_granules - scales_granules
    comptime codes_max_run_bytes = (
        codes_granules * KV_MAP_GRANULE_BYTES // QSA_CODES_MAP_SLOTS
    )
    comptime scales_max_run_bytes = (
        scales_granules * KV_MAP_GRANULE_BYTES // QSA_SCALES_MAP_SLOTS
    )
    comptime assert not deferred_kv or (
        qsa_compress_map_granules[kv_map_budget_bytes, POOL_DEFERRED]()
        <= KV_MAP_GRANULE_BUDGET
    ), "qsa compress: the maps exceed the core's granule budget"
    comptime assert not deferred_kv or (
        codes_granules >= 2 * QSA_CODES_MAP_SLOTS
        and (not I8_CODES or scales_granules >= 2 * QSA_SCALES_MAP_SLOTS)
    ), "qsa compress: a page map cannot hold its blocks in flight"
    comptime CodesMapT = (
        KVPageMap[
            codes_dtype,
            QSA_CODES_MAP_SLOTS,
            codes_max_run_bytes,
            codes_granules,
        ] if deferred_kv else NoPageMap
    )
    comptime ScalesMapT = (
        KVPageMap[
            DType.float16,
            QSA_SCALES_MAP_SLOTS,
            scales_max_run_bytes,
            max(scales_granules, 2),
        ] if deferred_kv else NoPageMap
    )
    comptime if deferred_kv:
        check_page_map_in_flight[QSA_CODES_MAP_SLOTS, codes_max_run_bytes]()
        check_page_map_in_flight[QSA_SCALES_MAP_SLOTS, scales_max_run_bytes]()
    var codes_map: CodesMapT
    var scales_map: ScalesMapT
    comptime if deferred_kv:
        # A page and its boundary crossing must fit the map's granules; the
        # pool's dims are runtime here, so the check is an early abort.
        if (
            codes_page_elems
            * size_of[Scalar[codes_dtype]]()
            // KV_MAP_GRANULE_BYTES
            + 2
            > codes_granules
        ):
            abort("qsa compress: one codes page exceeds the map budget")
        comptime if I8_CODES:
            if (
                scales_page_elems
                * size_of[Scalar[DType.float16]]()
                // KV_MAP_GRANULE_BYTES
                + 2
                > scales_granules
            ):
                abort("qsa compress: one scales page exceeds the map budget")
        codes_map = KVPageMap[
            codes_dtype,
            QSA_CODES_MAP_SLOTS,
            codes_max_run_bytes,
            codes_granules,
        ](kv_blocks, codes_page_elems)
        # Read only on the i8 path; the fp16 cache passes no scales pool.
        scales_map = KVPageMap[
            DType.float16,
            QSA_SCALES_MAP_SLOTS,
            scales_max_run_bytes,
            max(scales_granules, 2),
        ](idx_scales, scales_page_elems)
    else:
        codes_map = NoPageMap()
        scales_map = NoPageMap()
    var codes_map_ptr = Pointer(to=codes_map).as_unsafe_any_origin()
    var scales_map_ptr = Pointer(to=scales_map).as_unsafe_any_origin()
    var pool_map = RowRunMap[dtype](
        deferred_pool[dtype](block_keys, pool_elems)
    )

    var thread_id = UInt32(npu_thread_idx())
    var hvx = is_hvx(Int(thread_id))
    var dma = thread_id == QSA_DMA_THREAD
    if not (hvx or dma):
        return

    # Cores split the blocks to compress rather than the padded output rows,
    # so a batch of short sequences does not leave most cores scanning
    # padding.
    var total_valid = 0
    for b in range(batch_size):
        total_valid += _qsa_span_blocks[ratio, INCREMENTAL](
            key_counts, cache_lengths, b, max_blocks
        )
    var blocks_per_core = ceildiv(total_valid, num_cores)
    var valid_begin = Int(npu_core_idx()) * blocks_per_core
    var valid_end = min(valid_begin + blocks_per_core, total_valid)
    if valid_begin >= valid_end:
        return

    var vtcm = VTCMAllocator()
    comptime elem_bytes = size_of[Scalar[dtype]]()
    comptime freq_bytes = size_of[Scalar[freq_dtype]]()
    comptime block_bytes = ratio * head_dim * elem_bytes
    comptime wave_bytes = QSA_NUM_HVX_THREADS * block_bytes
    comptime freq_row_bytes = rotary_dim * freq_bytes
    comptime freq_wave_bytes = QSA_NUM_HVX_THREADS * freq_row_bytes

    var gamma_vtcm = vtcm.alloc[alignment=HVX_VECTOR_SIZE](
        head_dim * elem_bytes
    )
    var raw_ring = vtcm.alloc[alignment=HVX_VECTOR_SIZE](
        QSA_RING_STAGES * wave_bytes
    )
    var freq_ring = vtcm.alloc[alignment=HVX_VECTOR_SIZE](
        QSA_RING_STAGES * freq_wave_bytes
    )
    var scale_ring = vtcm.alloc[alignment=HVX_VECTOR_SIZE](
        QSA_RING_STAGES * QSA_NUM_HVX_THREADS * QSA_SCALE_SLOT_BYTES
    )
    var deq_ring = vtcm.alloc[alignment=HVX_VECTOR_SIZE](wave_bytes)

    if dma:
        var gamma_handle = DMAOps.submit_linear(
            thread_id,
            gamma.unsafe_bitcast[UInt8](),
            UInt32(head_dim * elem_bytes),
            gamma_vtcm,
            True,
            0,
        )
        _ = DMAOps.wait(gamma_handle)
    sync_hvx_and_dma_threads(thread_id)
    glm53_stamp(ST_QL_CK_GAMMA)

    var waves = ceildiv(valid_end - valid_begin, QSA_NUM_HVX_THREADS)

    # The DMA thread submits from one cursor; HVX lane `l` computes the
    # wave's block `l` from its own cursor, `QSA_NUM_HVX_THREADS` blocks
    # apart from wave to wave.
    var submit_batch = 0
    var submit_block = 0
    _qsa_advance[ratio, INCREMENTAL](
        submit_batch,
        submit_block,
        valid_begin,
        key_counts,
        cache_lengths,
        batch_size,
        max_blocks,
    )
    var lane_batch = submit_batch
    var lane_block = submit_block
    if hvx:
        _qsa_advance[ratio, INCREMENTAL](
            lane_batch,
            lane_block,
            Int(thread_id),
            key_counts,
            cache_lengths,
            batch_size,
            max_blocks,
        )

    var raw_handles = Array[UInt32, QSA_RING_STAGES * QSA_NUM_HVX_THREADS](
        fill=UInt32(0)
    )
    var freq_handles = Array[UInt32, QSA_RING_STAGES * QSA_NUM_HVX_THREADS](
        fill=UInt32(0)
    )
    var scale_handles = Array[UInt32, QSA_RING_STAGES * QSA_NUM_HVX_THREADS](
        fill=UInt32(0)
    )

    var primed = 0
    var next_wave = 0
    while primed < QSA_RING_STAGES - 1 and next_wave < waves:
        if dma:
            _qsa_submit_wave[
                dtype,
                freq_dtype,
                head_dim,
                rotary_dim,
                ratio,
                INCREMENTAL,
            ](
                raw_ring,
                freq_ring,
                raw_handles,
                freq_handles,
                primed,
                min(
                    QSA_NUM_HVX_THREADS,
                    valid_end - valid_begin - next_wave * QSA_NUM_HVX_THREADS,
                ),
                submit_batch,
                submit_block,
                batch_size,
                max_blocks,
                key_counts,
                cache_lengths,
                kv_blocks,
                kv_lookup_table,
                freqs_cis,
                page_size,
                lut_stride,
                num_layers,
                layer_idx,
                thread_id,
                rope_base,
                i8,
                idx_scales,
                scale_ring,
                scale_handles,
                codes_map_ptr,
                scales_map_ptr,
            )
        primed += 1
        next_wave += 1

    var available = primed
    var current_wave = 0
    var current_stage = 0
    var gamma_ptr = gamma_vtcm.unsafe_bitcast[Scalar[dtype]]()

    while available > 0:
        var lanes = min(
            QSA_NUM_HVX_THREADS,
            valid_end - valid_begin - current_wave * QSA_NUM_HVX_THREADS,
        )
        if dma:
            for lane in range(lanes):
                var handle_idx = current_stage * QSA_NUM_HVX_THREADS + lane
                _ = DMAOps.wait(raw_handles[handle_idx])
                _ = DMAOps.wait(freq_handles[handle_idx])
                if i8:
                    _ = DMAOps.wait(scale_handles[handle_idx])

        # The one barrier per wave: it publishes this wave's stage to the HVX
        # threads, and since it follows their compute of the previous wave,
        # the stage that wave read is free for the submit below.
        sync_hvx_and_dma_threads(thread_id)
        if current_wave == 0:
            glm53_stamp(ST_QL_CK_FIRST)

        var free_stage = (current_stage + available) % QSA_RING_STAGES
        var has_next = next_wave < waves
        if has_next:
            if dma:
                _qsa_submit_wave[
                    dtype,
                    freq_dtype,
                    head_dim,
                    rotary_dim,
                    ratio,
                    INCREMENTAL,
                ](
                    raw_ring,
                    freq_ring,
                    raw_handles,
                    freq_handles,
                    free_stage,
                    min(
                        QSA_NUM_HVX_THREADS,
                        valid_end
                        - valid_begin
                        - next_wave * QSA_NUM_HVX_THREADS,
                    ),
                    submit_batch,
                    submit_block,
                    batch_size,
                    max_blocks,
                    key_counts,
                    cache_lengths,
                    kv_blocks,
                    kv_lookup_table,
                    freqs_cis,
                    page_size,
                    lut_stride,
                    num_layers,
                    layer_idx,
                    thread_id,
                    rope_base,
                    i8,
                    idx_scales,
                    scale_ring,
                    scale_handles,
                    codes_map_ptr,
                    scales_map_ptr,
                )
            next_wave += 1

        if hvx:
            var lane = Int(thread_id)
            if lane < lanes:
                var raw_stage = raw_ring.unsafe_offset(
                    current_stage * wave_bytes + lane * block_bytes
                )
                var freq_stage = freq_ring.unsafe_offset(
                    current_stage * freq_wave_bytes + lane * freq_row_bytes
                )
                var out_block = (
                    _qsa_out_row[POOLED](out_rows, lane_batch) * row_stride
                    + _qsa_first_block[ratio, INCREMENTAL](
                        key_counts, cache_lengths, lane_batch, max_blocks
                    )
                    + lane_block
                )
                var keys_ptr = block_keys
                comptime if POOL_DEFERRED:
                    var first_elem = UInt64(out_block) * UInt64(head_dim)
                    # Drain this lane's stores before its run can be replaced.
                    if not pool_map.covers(first_elem, head_dim):
                        _syncht()
                    var left = (
                        _qsa_span_blocks[ratio, INCREMENTAL](
                            key_counts, cache_lengths, lane_batch, max_blocks
                        )
                        - lane_block
                    )
                    var va = pool_map.address(
                        first_elem,
                        head_dim,
                        min(QSA_POOL_MAP_BLOCKS, left) * head_dim,
                    )
                    keys_ptr = Pointer[Scalar[dtype], MutUnsafeAnyOrigin](
                        unsafe_from_address=va
                    )
                    out_block = 0
                if i8:
                    _qsa_compute_block_i8[
                        dtype,
                        freq_dtype,
                        head_dim,
                        rotary_dim,
                        ratio,
                    ](
                        raw_stage,
                        scale_ring.unsafe_offset(
                            (current_stage * QSA_NUM_HVX_THREADS + lane)
                            * QSA_SCALE_SLOT_BYTES
                        ),
                        deq_ring.unsafe_offset(lane * block_bytes),
                        freq_stage,
                        gamma_ptr,
                        keys_ptr,
                        out_block,
                        eps,
                    )
                else:
                    _qsa_compute_block[
                        dtype,
                        freq_dtype,
                        head_dim,
                        rotary_dim,
                        ratio,
                    ](
                        raw_stage,
                        freq_stage,
                        gamma_ptr,
                        keys_ptr,
                        out_block,
                        eps,
                    )
            _qsa_advance[ratio, INCREMENTAL](
                lane_batch,
                lane_block,
                QSA_NUM_HVX_THREADS,
                key_counts,
                cache_lengths,
                batch_size,
                max_blocks,
            )

        available -= 1
        if has_next:
            available += 1
        current_wave += 1
        current_stage = (current_stage + 1) % QSA_RING_STAGES

    # The lanes store their keys from HVX straight to DDR and the scorer
    # DMAs them on other cores after the caller's `global_barrier`, which
    # fences only its last arriver: each lane drains its own stores.
    if hvx:
        _syncht()
    glm53_stamp(ST_QL_CK_DRAIN)

    # Deferred-KV mode: the DMA thread has waited every wave's handles inside
    # the loop above, so every block DMA reading the pools has completed and
    # the mapped pages can go.
    comptime if deferred_kv:
        if dma:
            codes_map.release()
            scales_map.release()
    # The lanes' stores drained above.
    comptime if POOL_DEFERRED:
        if hvx:
            pool_map.release()


def qsa_compress_keys_npu[
    dtype: DType,
    freq_dtype: DType,
    head_dim: Int,
    rotary_dim: Int,
    ratio: Int,
    num_cores: Int,
    deferred_kv: Bool = False,
](
    block_keys: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs_cis: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, deferred_kv],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    max_blocks: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    eps: Float32,
):
    """Compresses every complete block of each sequence into
    `block_keys [batch_size * max_blocks, head_dim]`. `deferred_kv` passes
    the pool as a `DeferredBuffer` the launch maps none of."""
    var scales_arg: KVCacheArg[DType.float16, deferred_kv]
    comptime if deferred_kv:
        scales_arg = DeferredBuffer[DType.float16](
            unsafe_device_ptr=Pointer[
                Scalar[DType.float16], MutUnsafeAnyOrigin
            ].unsafe_dangling(),
            count=0,
        )
    else:
        scales_arg = Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling()
    _qsa_compress_keys_impl[
        dtype,
        freq_dtype,
        head_dim,
        rotary_dim,
        ratio,
        num_cores,
        False,
        False,
        deferred_kv,
    ](
        block_keys,
        kv_lookup_table,
        gamma,
        freqs_cis,
        key_counts,
        kv_lookup_table,
        kv_blocks,
        kv_lookup_table,
        batch_size,
        max_blocks,
        max_blocks,
        page_size,
        lut_stride,
        num_layers,
        layer_idx,
        eps,
        Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
        # The fp16 cache has no scales pool: a dangling pointer in pointer
        # mode, a zero-count stand-in the fp16 path never reads in deferred
        # mode.
        scales_arg,
        False,
    )


def qsa_compress_keys_pool_npu[
    dtype: DType,
    freq_dtype: DType,
    head_dim: Int,
    rotary_dim: Int,
    ratio: Int,
    num_cores: Int,
    INCREMENTAL: Bool,
    deferred_kv: Bool = False,
    codes_dtype: DType = DType.float16,
    POOL_DEFERRED: Bool = False,
](
    pool: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    pool_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs_cis: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: QsaCodesArg[dtype, deferred_kv, codes_dtype],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    max_blocks: Int,
    pool_stride: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    eps: Float32,
    # The rope base row, the scales pool and the i8 flag have no defaults:
    # the i8 cache passes the real scales pool and the fp16 cache a
    # stand-in, either way explicitly.
    rope_base: Pointer[Int32, MutUnsafeAnyOrigin],
    idx_scales: KVCacheArg[DType.float16, deferred_kv],
    i8: Bool,
    pool_elems: Int = 0,
):
    """Compresses into the persistent pool, sequence `b` into `pool_rows[b]`;
    `INCREMENTAL` compresses only the blocks this forward completed.
    `deferred_kv` and `POOL_DEFERRED` pass the codes pool and the pool unmapped.
    """
    _qsa_compress_keys_impl[
        dtype,
        freq_dtype,
        head_dim,
        rotary_dim,
        ratio,
        num_cores,
        True,
        INCREMENTAL,
        deferred_kv,
        codes_dtype,
        KV_PAGE_MAP_WINDOW_BYTES,
        POOL_DEFERRED,
    ](
        pool,
        pool_rows,
        gamma,
        freqs_cis,
        key_counts,
        cache_lengths,
        kv_blocks,
        kv_lookup_table,
        batch_size,
        max_blocks,
        pool_stride,
        page_size,
        lut_stride,
        num_layers,
        layer_idx,
        eps,
        rope_base,
        idx_scales,
        i8,
        pool_elems,
    )


def qsa_compress_keys_npu_dispatch[
    dtype: DType,
    freq_dtype: DType,
    head_dim: Int,
    rotary_dim: Int,
    ratio: Int,
    deferred_kv: Bool = False,
](
    block_keys: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs_cis: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    key_counts: Pointer[Int32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, deferred_kv],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    max_blocks: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    eps: Float32,
    ctx: DeviceContext,
) raises:
    comptime func = qsa_compress_keys_npu[
        dtype,
        freq_dtype,
        head_dim,
        rotary_dim,
        ratio,
        DRAGONFLY_NUM_CORES,
        deferred_kv,
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        block_keys,
        gamma,
        freqs_cis,
        key_counts,
        kv_blocks,
        kv_lookup_table,
        batch_size,
        max_blocks,
        page_size,
        lut_stride,
        num_layers,
        layer_idx,
        eps,
    )
