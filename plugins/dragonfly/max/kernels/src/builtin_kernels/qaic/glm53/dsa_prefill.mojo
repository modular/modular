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
"""Multi-token device bodies of a GLM-5.3-Flash DSA layer's prefill, between
the projections and `o_proj`.

Target: AI100 (aic100) and AI200 (aic200). Cores come from `num_cores`, HVX
threads and the VTCM budget from the target; every body takes its token count
at run time and a layer kernel calls it as a stage.

The separate ops' kernels (`indexer.mojo`) read and write DDR directly, one
launch each, so a launch boundary orders them. These bodies move every operand
by DMA and compute on VTCM, so they are safe to call from a longer launch, and
each folds the ops whose intermediates would otherwise cross DDR:

```text
dsa_pool_store_body       ring close, compress, int8 quantize and store of the
                          pooled keys, tail seed: `kpool_ring_close`,
                          `store_pooled`, `kpool_compress`, `kpool_seed_tail`,
                          `store_pooled` and the `ape` cast, with no `pooled`
                          or `closed` buffer
_kpool_append_kernel      the same ring close, compress and store with E4M3
                          keys and fp32 scales, and no tail seed: the stock
                          `attention.mla.kpool.append.paged`
dsa_select_expand_body    top-512 select, chunk merge and expand to the
                          2051-wide selection: `index_select` (and its merge)
                          and `kpool_expand_topk`, with no `pool_ids` buffer;
                          a row of at most 512 pools needs no scores at all
index_head_logits_body    `qs = (x . weights) * head_scale * dim_scale` from
                          the fp16 activation and weights: the two fp32 casts,
                          the router matmul and the `qs` scaling
index_k_norm_body         the indexer's `k_norm` over `[T, 128]`
head_transpose_body       `[T, H, E] <-> [H, T, E]` copies around the absorb
                          products
```

`dsa_pool_store_body` and `dsa_select_expand_body` run the separate ops'
arithmetic and leave the index cache, the tail ring and the selection
bit-identical to theirs. `index_head_logits_body` computes the same fp32 dot
and scaling but not the same bits (the dots differ at fp32 rounding: 3e-7 of
the row peak); `index_k_norm_body` is the decode stage `_indexer_small_stage`
over many rows, graded against float64.

Caller contract, for every body: it allocates VTCM from the base (a stage must
not hold VTCM across a call) and uses the launch's HVX threads, and
`index_head_logits_body` and `index_k_norm_body` meet barriers every thread
passes. Cross-core ordering between two stages is the layer's global barrier.
"""

import extensibility
from extensibility import Input, MutableInput, Tensor, TileTensorable

from std.math import ceildiv, divmod, iota
from std.math import min as vmin
from std.memory import bitcast
from std.utils import StaticTuple

from internal_utils.fp8_utils import compute_dynamic_fp8_scale

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import _syncht, sync_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    hmx_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..attention.msa_indexer_ops import (
    F32x32,
    I32x32,
    SEL_MERGE,
    SEL_TOPK,
    _f16_to_f32,
    msa_sel_bytes,
    select_row,
)
from ..layer_norm import _layer_norm
from ..quantize_fp8 import e4m3_codes, pack_codes
from ..utils import (
    DRAGONFLY_NUM_CORES,
    DRAGONFLY_VTCM_BYTES,
    HVX_BESIDE_HMX,
    require_packed_pages,
)
from qaic_max.dma import DMAOps
from .common import DMA_THREAD, NUM_COMPUTE_THREADS, split_range
from .dsa_decode_core import _close_pool, _copy, _dma, _vt, token_selection
from .indexer import (
    F16Ptr,
    F32Ptr,
    GLM53_INDEX_DIM,
    GLM53_INDEX_KPOOL,
    GLM53_INDEX_PAGE,
    GLM53_INDEX_POOL_TOPK,
    GLM53_INDEX_ROW,
    GLM53_INDEX_SELECTION_WIDTH,
    GLM53_INDEX_SEL_MAXC,
    GLM53_INDEX_LUT_ROW_BYTES,
    GLM53_INDEX_TOKEN_MAX_KEYS,
    GLM53_INDEX_TOPK,
    I32Ptr,
    I8Ptr,
    SelectionRows,
    TokenPositions,
    U32Ptr,
    _check_kg,
    _dim,
    _owner,
    _quantize_pool,
    physical_row,
    short_physical_rows,
)
from .moe_decode import _F16_LANES, _widen_f16
from .router_matmul import _router_tile

comptime _D = GLM53_INDEX_DIM
comptime _KP = GLM53_INDEX_KPOOL
comptime _PPP = GLM53_INDEX_PAGE // GLM53_INDEX_KPOOL
"""Pools per index page."""
comptime _TOPK = GLM53_INDEX_POOL_TOPK
comptime _WIDTH = GLM53_INDEX_SELECTION_WIDTH
comptime _F16 = 2
comptime _F32 = 4
comptime _LANES = HVX_BESIDE_HMX


@inline(.always)
def _up(x: Int, multiple: Int) -> Int:
    return (x + multiple - 1) // multiple * multiple


# ===----------------------------------------------------------------------=== #
# Pool store: ring close, compress, quantize, store, tail seed.
# ===----------------------------------------------------------------------=== #

comptime _PS_BASE = 4096
"""Past the 256 bytes the HMX bias init writes at the VTCM base and the
scorer's first words."""
comptime _PS_KEYS = 0
"""`[4, 128]` fp16: a pool's member keys, then (at `+1024`) their gate logits,
the layout of one tail ring slot."""
comptime _PS_GATES = _PS_KEYS + _KP * _D * _F16
comptime _PS_APE16 = _PS_GATES + _KP * _D * _F16
comptime _PS_APE = _PS_APE16 + _KP * _D * _F16
"""`[4, 128]` fp32."""
comptime _PS_QUANT = _PS_APE + _KP * _D * _F32
"""`_quantize_pool`'s stage: key, codes at +256, scale at +384."""
comptime _PS_CODES = _PS_QUANT + _D * _F16
"""The E4M3 codes, past the fp16 key."""
comptime _PS_SCALES = _PS_QUANT + 512
comptime _PS_SLOT = _up(_PS_SCALES + 128, 2048)
"""One HVX thread's VTCM."""
comptime _RING_BYTES = 2 * _KP * _D * _F16
"""One sequence's tail ring slot: keys, then gate logits."""


@inline(.always)
def _store_quantized(
    slot: Int,
    codes: I8Ptr,
    scales: F16Ptr,
    lut: U32Ptr,
    b: Int,
    pool: Int,
    max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    tid: Int,
):
    """Quantizes the pool key in the slot's stage to MXINT8 at block 128 and
    stores its codes and its scale (once per member row) into the paged index
    cache `[pages, 1, layers, 128, 1, 32]` int8 and `[pages, 1, layers, 128,
    1, 1]` fp16, as `_store_pooled_kernel` does."""
    var stage = slot + _PS_QUANT
    _quantize_pool(stage)
    var scale = F16Ptr(unsafe_from_address=stage + 384).unsafe_load(0)
    var rows = F16Ptr(unsafe_from_address=slot + _PS_SCALES)
    comptime for m in range(_KP):
        rows.unsafe_store(m, scale)
    var page = Int(lut.unsafe_load(b * max_pages + pool // _PPP))
    var code_page = num_layers * GLM53_INDEX_PAGE * GLM53_INDEX_ROW
    var scale_page = num_layers * GLM53_INDEX_PAGE * _F16
    var hc = _dma(
        tid,
        Int(codes)
        + page * code_page
        + layer_idx * GLM53_INDEX_PAGE * GLM53_INDEX_ROW
        + (pool % _PPP) * _D,
        stage + 256,
        _D,
    )
    _copy(
        tid,
        Int(scales)
        + page * scale_page
        + layer_idx * GLM53_INDEX_PAGE * _F16
        + (pool % _PPP) * _KP * _F16,
        slot + _PS_SCALES,
        _KP * _F16,
    )
    _ = DMAOps.wait(hc)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _pool_of_slot(slot: Int):
    """The pool key (fp16, in the slot's stage) of the four members staged in
    the slot, as `_kpool_compress_kernel` computes it: the decode core's
    `_close_pool` over the tail ring layout, with the fourth member read from
    the staging's last row."""
    _close_pool(
        slot + _PS_QUANT,
        F32Ptr(unsafe_from_address=slot + _PS_APE),
        F16Ptr(unsafe_from_address=slot + _PS_KEYS),
        F16Ptr(unsafe_from_address=slot + _PS_KEYS + (_KP - 1) * _D * _F16),
        F16Ptr(unsafe_from_address=slot + _PS_GATES + (_KP - 1) * _D * _F16),
    )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _close_and_seed(
    slot: Int,
    b: Int,
    k: F16Ptr,
    gate: F16Ptr,
    tail: F16Ptr,
    slot_idx: U32Ptr,
    cache_lengths: U32Ptr,
    row_offsets: U32Ptr,
    codes: I8Ptr,
    scales: F16Ptr,
    lut: U32Ptr,
    max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    tid: Int,
):
    """Sequence `b`'s ring close (the pending pool, when this call brings its
    missing members) and then its tail seed, in this order on one thread: the
    seed overwrites ring slots the close reads."""
    var cache_len = Int(cache_lengths.unsafe_load(b))
    var row_start = Int(row_offsets.unsafe_load(b))
    var n = Int(row_offsets.unsafe_load(b + 1)) - row_start
    var members = cache_len % _KP
    var ring = Int(tail) + Int(slot_idx.unsafe_load(b)) * _RING_BYTES
    if members != 0 and n >= _KP - members:
        var fresh = _KP - members
        var h0 = _dma(
            tid,
            slot + _PS_KEYS,
            ring,
            members * _D * _F16,
        )
        var h1 = _dma(
            tid,
            slot + _PS_GATES,
            ring + _KP * _D * _F16,
            members * _D * _F16,
        )
        var h2 = _dma(
            tid,
            slot + _PS_KEYS + members * _D * _F16,
            Int(k) + row_start * _D * _F16,
            fresh * _D * _F16,
        )
        var h3 = _dma(
            tid,
            slot + _PS_GATES + members * _D * _F16,
            Int(gate) + row_start * _D * _F16,
            fresh * _D * _F16,
        )
        _ = DMAOps.wait(h0)
        _ = DMAOps.wait(h1)
        _ = DMAOps.wait(h2)
        _ = DMAOps.wait(h3)
        _pool_of_slot(slot)
        _store_quantized(
            slot,
            codes,
            scales,
            lut,
            b,
            cache_len // _KP,
            max_pages,
            num_layers,
            layer_idx,
            tid,
        )
    var end = cache_len + n
    var first = max((end // _KP) * _KP, cache_len)
    var count = end - first
    if count > 0:
        var row = row_start + first - cache_len
        var h0 = _dma(
            tid, slot + _PS_KEYS, Int(k) + row * _D * _F16, count * _D * _F16
        )
        var h1 = _dma(
            tid,
            slot + _PS_GATES,
            Int(gate) + row * _D * _F16,
            count * _D * _F16,
        )
        _ = DMAOps.wait(h0)
        _ = DMAOps.wait(h1)
        var at = (first % _KP) * _D * _F16
        var h2 = _dma(tid, ring + at, slot + _PS_KEYS, count * _D * _F16)
        _copy(
            tid,
            ring + _KP * _D * _F16 + at,
            slot + _PS_GATES,
            count * _D * _F16,
        )
        _ = DMAOps.wait(h2)


@inline(.never)
def dsa_pool_store_body[
    num_cores: Int, ape_dtype: DType = DType.float32
](
    k: F16Ptr,
    gate: F16Ptr,
    ape: Pointer[Scalar[ape_dtype], MutUnsafeAnyOrigin],
    tail: F16Ptr,
    slot_idx: U32Ptr,
    cache_lengths: U32Ptr,
    row_offsets: U32Ptr,
    pool_row_offsets: U32Ptr,
    first_pool: I32Ptr,
    codes: I8Ptr,
    scales: F16Ptr,
    index_lut: U32Ptr,
    batch: Int,
    max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
):
    """The index cache and the tail ring after a step's `k` and `gate` rows:
    the work of `kpool_ring_close` and `store_pooled`, `kpool_compress` and
    `store_pooled`, and `kpool_seed_tail`, one pool or one sequence at a
    time, with no pooled-key buffer in DDR.

    Pool `r` of the step (a row of `pool_row_offsets`) is built from the four
    new tokens after the leading ones the ring owns and stored as pool
    `first_pool[b] + r - pool_row_offsets[b]` of its sequence; a sequence
    whose ring holds `cache_length % 4` members and that brings the rest
    closes its pending pool first, as pool `cache_length // 4`, from the ring
    and its first new tokens, and seeds the ring with the tokens past its last
    complete pool. The arithmetic is the decode core's (`_close_pool`), the
    int8 store the separate op's (`_quantize_pool`).

    HVX threads deal the sequences and the pools; no barrier inside. Every
    operand but the metadata arrays moves by DMA.

    Parameters:
        num_cores: NSPs the launch spans.
        ape_dtype: Float32 (the cache ops' operand) or Float16 (the stored
            weight, widened here: exact).
    """
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    if core >= cores:
        return
    var workers = cores * NUM_COMPUTE_THREADS
    var worker = core * NUM_COMPUTE_THREADS + tid
    var total = Int(pool_row_offsets.unsafe_load(batch))
    if worker >= batch and worker >= total:
        return
    var slot = _vt(_PS_BASE + tid * _PS_SLOT)

    comptime if ape_dtype == DType.float32:
        _copy(tid, slot + _PS_APE, Int(ape), _KP * _D * _F32)
    else:
        _copy(tid, slot + _PS_APE16, Int(ape), _KP * _D * _F16)
        var src = F16Ptr(unsafe_from_address=slot + _PS_APE16)
        var dst = F32Ptr(unsafe_from_address=slot + _PS_APE)
        _widen_f16(dst, src, 0, _KP * _D)

    for b in range(worker, batch, workers):
        _close_and_seed(
            slot,
            b,
            k,
            gate,
            tail,
            slot_idx,
            cache_lengths,
            row_offsets,
            codes,
            scales,
            index_lut,
            max_pages,
            num_layers,
            layer_idx,
            tid,
        )
    for r in range(worker, total, workers):
        var b = _owner(pool_row_offsets, batch, r)
        var first = Int(first_pool.unsafe_load(b))
        if first < 0:
            continue
        var cache_len = Int(cache_lengths.unsafe_load(b))
        var align = (_KP - cache_len % _KP) % _KP
        var token = (
            Int(row_offsets.unsafe_load(b))
            + align
            + (r - Int(pool_row_offsets.unsafe_load(b))) * _KP
        )
        var h0 = _dma(
            tid,
            slot + _PS_KEYS,
            Int(k) + token * _D * _F16,
            _KP * _D * _F16,
        )
        var h1 = _dma(
            tid,
            slot + _PS_GATES,
            Int(gate) + token * _D * _F16,
            _KP * _D * _F16,
        )
        _ = DMAOps.wait(h0)
        _ = DMAOps.wait(h1)
        _pool_of_slot(slot)
        _store_quantized(
            slot,
            codes,
            scales,
            index_lut,
            b,
            first + r - Int(pool_row_offsets.unsafe_load(b)),
            max_pages,
            num_layers,
            layer_idx,
            tid,
        )


def dsa_pool_store_kernel[
    num_cores: Int, ape_dtype: DType = DType.float32
](
    k: F16Ptr,
    gate: F16Ptr,
    ape: Pointer[Scalar[ape_dtype], MutUnsafeAnyOrigin],
    tail: F16Ptr,
    slot_idx: U32Ptr,
    cache_lengths: U32Ptr,
    row_offsets: U32Ptr,
    pool_row_offsets: U32Ptr,
    first_pool: I32Ptr,
    codes: I8Ptr,
    scales: F16Ptr,
    index_lut: U32Ptr,
    batch: Int,
    max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
):
    """Launches `dsa_pool_store_body`."""
    dsa_pool_store_body[num_cores, ape_dtype](
        k,
        gate,
        ape,
        tail,
        slot_idx,
        cache_lengths,
        row_offsets,
        pool_row_offsets,
        first_pool,
        codes,
        scales,
        index_lut,
        batch,
        max_pages,
        num_layers,
        layer_idx,
    )


def glm53_dsa_pool_store[
    ape_dtype: DType = DType.float32
](
    ctx: DeviceContext,
    k: F16Ptr,
    gate: F16Ptr,
    ape: Pointer[Scalar[ape_dtype], MutUnsafeAnyOrigin],
    tail: F16Ptr,
    slot_idx: U32Ptr,
    cache_lengths: U32Ptr,
    row_offsets: U32Ptr,
    pool_row_offsets: U32Ptr,
    first_pool: I32Ptr,
    codes: I8Ptr,
    scales: F16Ptr,
    index_lut: U32Ptr,
    batch: Int,
    max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches `dsa_pool_store_kernel` over `num_cores` NSPs."""
    if batch == 0:
        return
    var f = ctx.compile_function[
        dsa_pool_store_kernel[DRAGONFLY_NUM_CORES, ape_dtype]
    ]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        f,
        k,
        gate,
        ape,
        tail,
        slot_idx,
        cache_lengths,
        row_offsets,
        pool_row_offsets,
        first_pool,
        codes,
        scales,
        index_lut,
        batch,
        max_pages,
        num_layers,
        layer_idx,
    )


# ===----------------------------------------------------------------------=== #
# The stock append: E4M3 keys, fp32 scales, no tail seed.
# ===----------------------------------------------------------------------=== #


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _quantize_pool_e4m3(slot: Int, scale_ub: Float32):
    """Quantizes the pool key in the slot's stage to E4M3 codes
    at `_PS_CODES`, with its fp32 scale once per member row at `_PS_SCALES`.

    The scale and the product with its reciprocal follow `_store_pool_key`
    (`mla_index_kpool.mojo`).
    A division by the scale would round some ties the other way.
    """
    # SAFETY: `slot` is `_PS_SLOT` bytes of this thread's VTCM.
    # It and the three offsets used here are multiples of 128,
    # so the accesses have the alignment they name,
    # and the slot has 128 bytes at `_PS_SCALES` for the `_KP` fp32 scales.
    comptime WIDTH = Int(F32x32.length)
    comptime assert _D == 4 * WIDTH, "`pack_codes` takes four vectors"
    var key = ImmPointer[Float16, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=slot + _PS_QUANT
    )
    var x = StaticTuple[F32x32, _D // WIDTH](fill=F32x32(0))
    var peak = I32x32(0)
    comptime for g in range(_D // WIDTH):
        x[g] = _f16_to_f32(
            key.unsafe_load[width=WIDTH, alignment=WIDTH * _F16](g * WIDTH)
        )
        # Magnitudes order as their bits, so the integer max is exact.
        peak = max(peak, bitcast[DType.int32](x[g]) & I32x32(0x7FFFFFFF))
    var scale, recip = compute_dynamic_fp8_scale[DType.float8_e4m3fn](
        bitcast[DType.float32](peak.reduce_max()), scale_ub
    )
    var recip_vec = F32x32(recip)
    var codes = MutPointer[UInt8, MutUnsafeUntrackedOrigin](
        unsafe_from_address=slot + _PS_CODES
    )
    codes.unsafe_store[alignment=HVX_VECTOR_SIZE](
        pack_codes(
            e4m3_codes(x[0] * recip_vec),
            e4m3_codes(x[1] * recip_vec),
            e4m3_codes(x[2] * recip_vec),
            e4m3_codes(x[3] * recip_vec),
        )
    )
    var rows = MutPointer[Float32, MutUnsafeUntrackedOrigin](
        unsafe_from_address=slot + _PS_SCALES
    )
    comptime for m in range(_KP):
        rows.unsafe_store(m, scale)


@inline(.always)
def _stage_pool(
    slot: Int,
    members: Int,
    ring: Int,
    k: ImmPointer[Float16, _],
    gate: ImmPointer[Float16, _],
    row: Int,
    tid: Int,
):
    """Loads a pool into the thread's VTCM slot:
    its first `members` tokens from the ring slot at `ring`,
    and the rest from the step's rows at `row`."""
    var held_bytes = members * _D * _F16
    var fresh_bytes = _KP * _D * _F16 - held_bytes
    var src = row * _D * _F16
    var h0 = _dma(tid, slot + _PS_KEYS + held_bytes, Int(k) + src, fresh_bytes)
    var h1 = _dma(
        tid, slot + _PS_GATES + held_bytes, Int(gate) + src, fresh_bytes
    )
    if members != 0:
        _copy(tid, slot + _PS_KEYS, ring, held_bytes)
        _copy(tid, slot + _PS_GATES, ring + _KP * _D * _F16, held_bytes)
    _ = DMAOps.wait(h0)
    _ = DMAOps.wait(h1)


@inline(.always)
def _page_id(
    table: ImmPointer[UInt32, _], b: Int, columns: Int, column: Int
) -> UInt32:
    """The page id of sequence `b` in `column` of its table.
    A column past the table gives an id past every cache,
    since the load would return a page of the next sequence."""
    if column >= columns:
        return UInt32.max
    # SAFETY: `b` is a sequence of the batch, `column` is in its row,
    # and the caller's table has `columns` ids for every sequence.
    return table.unsafe_load(b * columns + column)


@inline(.always)
def _store_pool_rows(
    tid: Int,
    src: Int,
    cache: Int,
    page: UInt32,
    num_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    entry: Int,
    row_bytes: Int,
):
    """Writes the cache rows of a pool, entry `entry` of its page.
    A page id past the cache is skipped, as the stock store does."""
    if page >= UInt32(num_pages):
        return
    var row = (
        Int(page) * num_layers + layer_idx
    ) * GLM53_INDEX_PAGE + entry * _KP
    _copy(tid, cache + row * row_bytes, src, _KP * row_bytes)


def _kpool_append_kernel(
    k: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    gate: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    ape: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    tail: ImmPointer[Float16, ImmUnsafeUntrackedOrigin],
    slot_idx: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    cache_lengths: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    row_offsets: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    codes: MutPointer[UInt8, MutUnsafeUntrackedOrigin],
    scales: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    index_lut: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    scales_lut: ImmPointer[UInt32, ImmUnsafeUntrackedOrigin],
    scale_ub: Float32,
    batch: Int,
    max_pages: Int,
    scales_max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    num_pages: Int,
    scales_num_pages: Int,
):
    """`kpool_append_ragged_paged` (`mla_index_kpool.mojo`):
    every pool the step completes, pooled, quantized to E4M3,
    and stored with its fp32 scale.

    The pools of a step are numbered in sequence order and dealt to the HVX
    threads of all cores in turn.
    Each thread finds its own from a running count over the batch,
    so no thread waits for another and there is no barrier.
    A sequence with cached tokens in an open pool closes that pool first,
    from the ring and its first new tokens.
    The ring is only read, as the graph seeds it in a later op.

    Eight pools share a 128-byte line of the scales and can belong to
    different cores, so the scales are written only by DMA, as the codes are.
    """
    comptime assert (
        _PS_BASE + NUM_COMPUTE_THREADS * _PS_SLOT <= DRAGONFLY_VTCM_BYTES
    ), "the append's VTCM fits"
    var tid = npu_thread_idx()
    if tid >= NUM_COMPUTE_THREADS:
        return
    var workers = npu_num_cores() * NUM_COMPUTE_THREADS
    var worker = npu_core_idx() * NUM_COMPUTE_THREADS + tid
    var slot = _vt(_PS_BASE + tid * _PS_SLOT)
    var has_ape = False
    var seen = 0
    # SAFETY: the launch passes `batch` cache lengths and ring slots,
    # and `batch + 1` row offsets.
    for b in range(batch):
        var cache_len = Int(cache_lengths.unsafe_load(b))
        var row_start = Int(row_offsets.unsafe_load(b))
        var n = Int(row_offsets.unsafe_load(b + 1)) - row_start
        var first, held = divmod(cache_len, _KP)
        var completed = (cache_len + n) // _KP - first
        var mine = (worker - seen) % workers
        # SAFETY: `_page_id` checks the column,
        # and the check of the page id skips an unmapped page.
        # `slot_idx` and the rows are in bounds as `glm53_kpool_append` asks.
        for j in range(mine, completed, workers):
            if not has_ape:
                _copy(tid, slot + _PS_APE, Int(ape), _KP * _D * _F32)
                has_ape = True
            var pool = first + j
            _stage_pool(
                slot,
                held if j == 0 else 0,
                Int(tail) + Int(slot_idx.unsafe_load(b)) * _RING_BYTES,
                k,
                gate,
                row_start + max(pool * _KP - cache_len, 0),
                tid,
            )
            _pool_of_slot(slot)
            _quantize_pool_e4m3(slot, scale_ub)
            # The stores land before the DMA reads them back.
            _syncht()
            var column, entry = divmod(pool, _PPP)
            _store_pool_rows(
                tid,
                slot + _PS_CODES,
                Int(codes),
                _page_id(index_lut, b, max_pages, column),
                num_pages,
                num_layers,
                layer_idx,
                entry,
                GLM53_INDEX_ROW,
            )
            _store_pool_rows(
                tid,
                slot + _PS_SCALES,
                Int(scales),
                _page_id(scales_lut, b, scales_max_pages, column),
                scales_num_pages,
                num_layers,
                layer_idx,
                entry,
                _F32,
            )
        seen += completed


def glm53_kpool_append(
    ctx: DeviceContext,
    k: ImmPointer[Float16, _],
    gate: ImmPointer[Float16, _],
    ape: ImmPointer[Float32, _],
    tail: ImmPointer[Float16, _],
    slot_idx: ImmPointer[UInt32, _],
    cache_lengths: ImmPointer[UInt32, _],
    row_offsets: ImmPointer[UInt32, _],
    codes: MutPointer[UInt8, _],
    scales: MutPointer[Float32, _],
    index_lut: ImmPointer[UInt32, _],
    scales_lut: ImmPointer[UInt32, _],
    scale_ub: Float32,
    batch: Int,
    max_pages: Int,
    scales_max_pages: Int,
    num_layers: Int,
    layer_idx: Int,
    num_pages: Int,
    scales_num_pages: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches `_kpool_append_kernel` over `num_cores` NSPs.

    `codes` is `[num_pages, 1, num_layers, 128, 1, 32]` E4M3 bytes,
    and `scales` is `[scales_num_pages, 1, num_layers, 128, 1, 1]` fp32,
    each with its own page table of `max_pages` or `scales_max_pages` columns.
    A pool whose page id is past the cache, or whose column is past the table,
    is not stored there.

    Safety:
        Nothing checks these, so the caller has to ensure them:

        - Every buffer stays alive until the launch completes.
        - `layer_idx` is in `[0, num_layers)`.
        - There are `batch` cache lengths and `batch` ring slots,
          and each slot is one of `tail`.
        - There are `batch + 1` row offsets, which never decrease,
          and none is past the rows of `k` or `gate`.
        - `ape` is `[4, 128]`.
        - `k`, `gate`, `ape`, and `tail` are packed.
        - Each table is packed and has `batch` rows.
        - No two pools that the step completes share a row of a cache,
          since the threads write in no fixed order.
    """
    if batch == 0:
        return
    var f = ctx.compile_function[_kpool_append_kernel]()
    # SAFETY: the casts only drop the origins, and the docstring makes the
    # lifetimes the duty of the caller.
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        f,
        k.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        gate.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        ape.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        tail.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        slot_idx.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        cache_lengths.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        row_offsets.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        codes.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        scales.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        index_lut.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        scales_lut.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        scale_ub,
        batch,
        max_pages,
        scales_max_pages,
        num_layers,
        layer_idx,
        num_pages,
        scales_num_pages,
    )


@extensibility.register("attention.mla.kpool.append.paged", DRAGONFLY)
struct MlaKpoolAppendPaged:
    """The stock `attention.mla.kpool.append.paged` op for fp16 keys.

    The operands are those of the stock op (`MLAKPoolAppendPaged`):
    `tail [slots, 2, 4, 128]`, `k` and `gate [T, 128]` fp16,
    `ape [4, 128]` fp32, and an index cache of `float8_e4m3fn` keys
    `[pages, 1, layers, 128, 1, 32]` with fp32 scales
    `[pages, 1, layers, 128, 1, 1]`, each with its own page table.
    `max_prompt_length` and `max_cache_length` are not read.

    Known limits: pools of 4, keys of 128 channels,
    and packed pages of 128 tokens.
    The keys have to be finite, since the pooling can lose a NaN.
    """

    @staticmethod
    def execute[
        *,
        head_dim: Int,
        kpool: Int,
        quantization_granularity: Int,
    ](
        # Read only. It is mutable to order this op before the tail seed.
        tail: Some[MutableInput & TileTensorable],
        k: Some[Input & TileTensorable],
        gate: Some[Input & TileTensorable],
        ape: Some[Input & TileTensorable],
        input_row_offsets: Some[Input & TileTensorable],
        slot_idx: Some[Input & TileTensorable],
        scale_ub: Float32,
        kv_blocks: Some[MutableInput & TileTensorable],
        page_stride: Some[Input & TileTensorable],
        cache_lengths: Some[Input & TileTensorable],
        kv_lookup_table: Some[Input & TileTensorable],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        k_scales_blocks: Some[MutableInput & TileTensorable],
        scales_page_stride: Some[Input & TileTensorable],
        k_scales_lookup_table: Some[Input & TileTensorable],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime name = "attention.mla.kpool.append.paged"
        comptime scales_name = "attention.mla.kpool.append.paged (scales)"
        comptime assert type_of(tail).rank == 4
        comptime assert type_of(k).rank == 2
        comptime assert type_of(gate).rank == 2
        comptime assert type_of(ape).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(slot_idx).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(page_stride).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(k_scales_blocks).rank == 6
        comptime assert type_of(scales_page_stride).rank == 1
        comptime assert type_of(k_scales_lookup_table).rank == 2
        comptime assert (
            kpool == _KP
        ), "kpool.append.paged on QAIC: only kpool 4 is compiled"
        comptime assert (
            head_dim == _D
        ), "kpool.append.paged on QAIC: only head_dim 128 is compiled"
        comptime assert (
            type_of(k).dtype == .float16 and type_of(gate).dtype == .float16
        ), "kpool.append.paged on QAIC: only fp16 keys and gates are compiled"
        comptime assert type_of(tail).dtype == type_of(k).dtype, (
            "kpool.append.paged on QAIC: the tail ring must have the dtype of"
            " the keys"
        )
        comptime assert type_of(ape).dtype == .float32
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(slot_idx).dtype == .uint32
        comptime assert type_of(page_stride).dtype == .int64
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(kv_lookup_table).dtype == .uint32
        comptime assert type_of(scales_page_stride).dtype == .int64
        comptime assert type_of(k_scales_lookup_table).dtype == .uint32
        comptime assert (
            type_of(kv_blocks).dtype == .float8_e4m3fn
            and type_of(k_scales_blocks).dtype == .float32
        ), "kpool.append.paged on QAIC: only e4m3fn keys with fp32 scales"
        comptime assert (
            quantization_granularity >= _D
        ), "kpool.append.paged on QAIC: only one scale per pooled key"
        comptime assert (
            type_of(kv_blocks)._shape_types[3].static_value == GLM53_INDEX_PAGE
        ), "kpool.append.paged on QAIC: only pages of 128 tokens"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                t"{name}: unsupported target {ctx.target.device_kind_label()}"
            )
        require_packed_pages(page_stride.to_tile_tensor[.int64](), name)
        require_packed_pages(
            scales_page_stride.to_tile_tensor[.int64](), scales_name
        )
        _check_kg(name, k, gate, input_row_offsets, cache_lengths)
        var batch = _dim[0](cache_lengths)
        var num_layers = _dim[2](kv_blocks)
        if _dim[1](tail) != 2 or _dim[2](tail) != _KP or _dim[3](tail) != _D:
            raise Error(t"{name}: tail must be [slots, 2, 4, 128]")
        if _dim[0](ape) != _KP or _dim[1](ape) != _D:
            raise Error(t"{name}: ape must be [4, 128]")
        if (
            _dim[0](slot_idx) != batch
            or _dim[0](kv_lookup_table) != batch
            or _dim[0](k_scales_lookup_table) != batch
        ):
            raise Error(
                t"{name}: slot_idx and the page tables need a row per sequence"
            )
        if (
            _dim[1](kv_blocks) != 1
            or _dim[4](kv_blocks) != 1
            or _dim[5](kv_blocks) != GLM53_INDEX_ROW
            or _dim[1](k_scales_blocks) != 1
            or _dim[2](k_scales_blocks) != num_layers
            or _dim[3](k_scales_blocks) != GLM53_INDEX_PAGE
            or _dim[4](k_scales_blocks) != 1
            or _dim[5](k_scales_blocks) != 1
        ):
            raise Error(
                t"{name}: the cache must be [pages, 1, layers, 128, 1, 32]"
                t" with scales [pages, 1, layers, 128, 1, 1]"
            )
        if Int(layer_idx) >= num_layers:
            raise Error(t"{name}: layer_idx is past the cache's layers")
        if _dim[0](k) == 0:
            # An empty `k` has no address to launch with.
            return
        # SAFETY: an E4M3 code is one byte, so the bitcast of `kv_blocks`
        # keeps the element size and count.
        # The graph keeps the buffers alive until the launch completes,
        # and the caller of the op passes the offsets, slots, and page tables
        # that `glm53_kpool_append` asks for.
        glm53_kpool_append(
            ctx,
            k.to_tile_tensor[.float16]().unsafe_ptr(),
            gate.to_tile_tensor[.float16]().unsafe_ptr(),
            ape.to_tile_tensor[.float32]().unsafe_ptr(),
            tail.to_tile_tensor[.float16]().unsafe_ptr(),
            slot_idx.to_tile_tensor[.uint32]().unsafe_ptr(),
            cache_lengths.to_tile_tensor[.uint32]().unsafe_ptr(),
            input_row_offsets.to_tile_tensor[.uint32]().unsafe_ptr(),
            kv_blocks.to_tile_tensor[.float8_e4m3fn]()
            .unsafe_ptr()
            .unsafe_bitcast[UInt8](),
            k_scales_blocks.to_tile_tensor[.float32]().unsafe_ptr(),
            kv_lookup_table.to_tile_tensor[.uint32]().unsafe_ptr(),
            k_scales_lookup_table.to_tile_tensor[.uint32]().unsafe_ptr(),
            scale_ub,
            batch,
            _dim[1](kv_lookup_table),
            _dim[1](k_scales_lookup_table),
            num_layers,
            Int(layer_idx),
            _dim[0](kv_blocks),
            _dim[0](k_scales_blocks),
        )


# ===----------------------------------------------------------------------=== #
# Select and expand.
# ===----------------------------------------------------------------------=== #


struct _SelectVtcm[MAXC: Int, kpool: Int = _KP]:
    """One lane's VTCM of `dsa_select_expand_body` at pool size `kpool`."""

    comptime TOPK = GLM53_INDEX_TOPK // Self.kpool
    comptime WIDTH = GLM53_INDEX_TOPK + Self.kpool - 1
    comptime NCH_MAX = Self.MAXC // Self.TOPK
    comptime MERGE_WORDS = 2 * Self.NCH_MAX * Self.TOPK
    comptime BASE = 4096
    comptime CAND = 0
    comptime ROW = _up(Self.CAND + msa_sel_bytes(Self.MAXC), 2048)
    comptime MERGE = _up(Self.ROW + Self.MAXC * _F32, 2048)
    comptime TMP = _up(Self.MERGE + Self.MERGE_WORDS * _F32, 2048)
    comptime IDS = _up(Self.TMP + Self.TOPK * _F32, 2048)
    comptime SEL = _up(Self.IDS + Self.TOPK * _F32, 2048)
    comptime SEL_VECTORS = ceildiv(Self.WIDTH, 32)
    comptime LUT = _up(Self.SEL + Self.SEL_VECTORS * 128, 2048)
    """At `kpool` 1: the request's MLA page-table row (`physical_row`)."""
    comptime GROUPS_MAX = 1 if Self.kpool == _KP else ceildiv(
        ceildiv(GLM53_INDEX_TOKEN_MAX_KEYS, Self.MAXC), Self.NCH_MAX
    )
    """Groups of `NCH_MAX` chunks a row splits into at most."""
    comptime TOP = _up(Self.LUT + GLM53_INDEX_LUT_ROW_BYTES + 128, 2048)
    """At `kpool` 1: the groups' winners, scores then ids, past one group."""
    comptime SLOT = _up(
        Self.LUT if Self.kpool
        == _KP else Self.TOP + 2 * Self.GROUPS_MAX * Self.TOPK * _F32,
        2048,
    )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _short_selection[kpool: Int = _KP](sel: I32Ptr, visible: Int):
    """A row of at most `TOPK` keys (512 complete pools, or 2048 tokens)
    selects every visible position, in order, then -1: what the
    select-everything branch of `_select_rows` and the expansion produce."""
    var col = iota[DType.int32, 32]()
    var limit = I32x32(Int32(visible))
    for v in range(_SelectVtcm[GLM53_INDEX_SEL_MAXC, kpool].SEL_VECTORS):
        sel.unsafe_store[alignment=128](
            v * 32, col.lt(limit).select(col, I32x32(-1))
        )
        col += I32x32(32)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _select_ids[
    MAXC: Int, kpool: Int = _KP
](ids: I32Ptr, slot: Int, score_row: Int, pools: Int, lane: Int,):
    """The top `TOPK` keys (512 pools, or 2048 tokens) of a row of `pools >
    TOPK` scores in DDR at `score_row` into `ids`, by score and ties to the
    smaller key. Rows at most `MAXC` keys rank in one select pass over their
    scores in VTCM; longer ones rank each chunk, then merge the chunks'
    winners, as `_select_rows` and `_merge_rows` do: at `kpool` 1 past
    `NCH_MAX` chunks, each group of that many first, then the groups'
    winners in group order."""
    comptime V = _SelectVtcm[MAXC, kpool]
    var row = I32Ptr(unsafe_from_address=slot + V.ROW)
    var cand = Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=slot + V.CAND
    )
    if pools <= MAXC:
        _copy(lane, slot + V.ROW, score_row, pools * _F32)
        _ = select_row[SEL_TOPK, MAXC](cand, row, ids, pools, V.TOPK)
        return
    var nch = ceildiv(pools, MAXC)
    var merge = I32Ptr(unsafe_from_address=slot + V.MERGE)
    var mscores = merge.unsafe_bitcast[Float32]()
    var tmp = I32Ptr(unsafe_from_address=slot + V.TMP)
    var rscores = row.unsafe_bitcast[Float32]()
    var groups = 1
    comptime if kpool != _KP:
        groups = ceildiv(nch, V.NCH_MAX)
    var top = I32Ptr(unsafe_from_address=slot + V.TOP)
    for c in range(nch):
        var nc = min(MAXC, pools - c * MAXC)
        _copy(lane, slot + V.ROW, score_row + c * MAXC * _F32, nc * _F32)
        _ = select_row[SEL_TOPK, MAXC](cand, row, tmp, nc, V.TOPK)
        var first = 0
        var ids_at = nch * V.TOPK
        comptime if kpool != _KP:
            # Each group of `NCH_MAX` chunks fills the merge region alone.
            first = c // V.NCH_MAX * V.NCH_MAX
            ids_at = min(V.NCH_MAX, nch - first) * V.TOPK
        for j in range(V.TOPK):
            var id = Int(tmp.unsafe_load(j))
            var at = (c - first) * V.TOPK + j
            if id >= 0:
                mscores.unsafe_store(at, rscores.unsafe_load(id))
                merge.unsafe_store(ids_at + at, Int32(c * MAXC + id))
            else:
                mscores.unsafe_store(at, Float32.min)
                merge.unsafe_store(ids_at + at, Int32(-1))
        comptime if kpool != _KP:
            if groups > 1 and (c + 1 == nch or (c + 1) % V.NCH_MAX == 0):
                # The group's top `TOPK` by score, ties to the earlier
                # candidate, with their scores, to the groups' winners.
                var g = c // V.NCH_MAX
                _ = select_row[SEL_TOPK, MAXC](cand, merge, tmp, ids_at, V.TOPK)
                for j in range(V.TOPK):
                    var at = Int(tmp.unsafe_load(j))
                    var to = g * V.TOPK + j
                    if at >= 0:
                        top.unsafe_bitcast[Float32]().unsafe_store(
                            to, mscores.unsafe_load(at)
                        )
                        top.unsafe_store(
                            groups * V.TOPK + to, merge.unsafe_load(ids_at + at)
                        )
                    else:
                        top.unsafe_bitcast[Float32]().unsafe_store(
                            to, Float32.min
                        )
                        top.unsafe_store(groups * V.TOPK + to, Int32(-1))
    if groups > 1:
        _ = select_row[SEL_MERGE, MAXC](cand, top, ids, groups * V.TOPK, V.TOPK)
        return
    _ = select_row[SEL_MERGE, MAXC](cand, merge, ids, nch * V.TOPK, V.TOPK)


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _expand_ids(sel: I32Ptr, ids: I32Ptr, visible: Int):
    """`_expand_kernel` on one row: each valid pool as its 4 positions, then
    the `visible % 4` tail positions, then -1.

    More than 512 candidates with finite scores fill all 512 slots, so the
    pools expand in place, 32 ids to 128 positions a step; a slot left at -1
    (a score that cannot rank) takes the separate expand's compaction."""
    var tail_count = visible % _KP
    var least = I32x32(Int32.max)
    for j in range(0, _TOPK, 32):
        least = vmin(least, ids.unsafe_load[width=32, alignment=128](j))
    if least.reduce_min() < 0:
        var col = 0
        for j in range(_TOPK):
            var pid = Int(ids.unsafe_load(j))
            if pid >= 0:
                comptime for m in range(_KP):
                    sel.unsafe_store(col + m, Int32(pid * _KP + m))
                col += _KP
        for i in range(tail_count):
            sel.unsafe_store(col + i, Int32(visible - tail_count + i))
        col += tail_count
        for c in range(col, _WIDTH):
            sel.unsafe_store(c, Int32(-1))
        return
    var member = iota[DType.int32, 4 * 32]() & 3
    for j in range(0, _TOPK, 32):
        var first = ids.unsafe_load[width=32, alignment=128](j) * Int32(_KP)
        var twice = first.interleave(first)
        sel.unsafe_store[alignment=128](
            j * _KP, twice.interleave(twice) + member
        )
    for i in range(_WIDTH - _TOPK * _KP):
        sel.unsafe_store(
            _TOPK * _KP + i,
            Int32(visible - tail_count + i) if i < tail_count else Int32(-1),
        )


@inline(.never)
def _select_expand_row[
    MAXC: Int, kpool: Int = _KP, R: SelectionRows = TokenPositions
](
    scores: F32Ptr,
    selection: I32Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    t: Int,
    mnp: Int,
    lane: Int,
    rows: R,
):
    """Query row `t`'s `[2051]` selection: the top-512 pools of its scores,
    each as its 4 positions, then the tail, then -1, as `_select_rows` and
    `_expand_kernel` build it. Each step is its own function so the HVX
    frames of the unrolled vector code and of `select_row` do not stack. At
    `kpool` 1 the row is the top 2048 tokens (`token_selection`), with no
    expansion, as their physical MLA cache rows (`rows`)."""
    comptime V = _SelectVtcm[MAXC, kpool]
    var slot = _vt(V.BASE + lane * V.SLOT)
    var b = _owner(row_offsets, batch, t)
    var visible = (
        Int(cache_lengths.unsafe_load(b))
        + t
        - Int(row_offsets.unsafe_load(b))
        + 1
    )
    var pools = visible // kpool
    var sel = I32Ptr(unsafe_from_address=slot + V.SEL)
    if pools <= V.TOPK:
        comptime if R.physical:
            short_physical_rows[V.SEL_VECTORS](
                sel,
                visible,
                rows.page_table(b),
                rows.table_pages(),
                rows.blocks(),
            )
        else:
            _short_selection[kpool](sel, visible)
    else:
        var ids = I32Ptr(unsafe_from_address=slot + V.IDS)
        _select_ids[MAXC, kpool](
            ids, slot, Int(scores) + t * mnp * _F32, pools, lane
        )
        comptime if kpool == _KP:
            _expand_ids(sel, ids, visible)
        else:
            token_selection(sel, ids)
            comptime if R.physical:
                physical_row(lane, rows, b, visible, sel, V.TOPK, slot + V.LUT)
    _copy(
        lane,
        Int(selection) + t * V.WIDTH * _F32,
        slot + V.SEL,
        V.WIDTH * _F32,
    )


@inline(.never)
def dsa_select_expand_body[
    num_cores: Int,
    MAXC: Int = GLM53_INDEX_SEL_MAXC,
    kpool: Int = _KP,
    R: SelectionRows = TokenPositions,
](
    scores: F32Ptr,
    selection: I32Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    total_q: Int,
    mnp: Int,
    rows: R,
):
    """`selection [total_q, 2051]` from the scorer's `scores [total_q, mnp]`:
    the work of the select (and merge) launches and `kpool_expand_topk`, with
    no `pool_ids` buffer. A row of at most 512 complete pools selects every
    visible position in order and reads no score, so a step whose rows are all
    that short does not need the scorer: `scores` is then never read.

    HVX lanes deal the rows; no barrier inside; scores and selections move by
    DMA. A row past `MAXC * MAXC // TOPK` keys (at `kpool` 1 past
    `GLM53_INDEX_TOKEN_MAX_KEYS`) is unsupported (the host launcher raises,
    as the separate select does).

    At `kpool` 1 (the token-level indexer) the keys are tokens: `selection
    [total_q, 2048]` holds each row's top 2048 tokens, or all of them in
    order when it sees at most 2048, as their physical rows of the MLA cache
    (`MlaCacheRows`), then -1.

    Parameters:
        num_cores: NSPs the launch spans.
        MAXC: Keys one select pass ranks; longer rows rank chunks of it and
            merge their winners.
        kpool: Tokens per index key: 4 (GLM-5.3-Flash) or 1.
        R: What a kept key is written as: `TokenPositions` at `kpool` 4,
            `MlaCacheRows` at 1.
    """
    comptime assert R.physical == (
        kpool == 1
    ), "a token select writes physical rows; a pool select, positions"
    comptime assert _SelectVtcm[
        MAXC, kpool
    ].SLOT * _LANES <= DRAGONFLY_VTCM_BYTES - (
        256 << 10
    ), "the select's VTCM fits"
    var tid = Int(npu_thread_idx())
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    if core >= cores or tid >= _LANES or tid == Int(hmx_thread_id()):
        return
    var workers = cores * _LANES
    for t in range(core * _LANES + tid, total_q, workers):
        _select_expand_row[MAXC, kpool, R](
            scores,
            selection,
            row_offsets,
            cache_lengths,
            batch,
            t,
            mnp,
            tid,
            rows,
        )


def dsa_select_expand_kernel[
    num_cores: Int, MAXC: Int = GLM53_INDEX_SEL_MAXC, kpool: Int = _KP
](
    scores: F32Ptr,
    selection: I32Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    total_q: Int,
    mnp: Int,
):
    """Launches `dsa_select_expand_body` (positions: `kpool` 4)."""
    dsa_select_expand_body[num_cores, MAXC, kpool](
        scores,
        selection,
        row_offsets,
        cache_lengths,
        batch,
        total_q,
        mnp,
        TokenPositions(),
    )


def glm53_dsa_select_expand[
    MAXC: Int = GLM53_INDEX_SEL_MAXC, kpool: Int = _KP
](
    ctx: DeviceContext,
    scores: F32Ptr,
    selection: I32Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    total_q: Int,
    mnp: Int,
    max_pools: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
) raises:
    """Launches `dsa_select_expand_kernel`. Raises past a context the one
    merge level covers, as `glm53_index_score_topk` does; `max_pools` counts
    keys (pools of `kpool` tokens)."""
    if total_q == 0:
        return
    if ceildiv(max(max_pools, 1), MAXC) * _SelectVtcm[MAXC, kpool].TOPK > MAXC:
        raise Error(
            "glm53 indexer: a context of ",
            max_pools * kpool,
            " tokens needs a second merge level",
        )
    var f = ctx.compile_function[
        dsa_select_expand_kernel[DRAGONFLY_NUM_CORES, MAXC, kpool]
    ]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        f,
        scores,
        selection,
        row_offsets,
        cache_lengths,
        batch,
        total_q,
        mnp,
    )


# ===----------------------------------------------------------------------=== #
# The indexer's `qs`: head logits from the fp16 activation.
# ===----------------------------------------------------------------------=== #

comptime _QS_TILE: Int = 64
"""Tokens per tile of `index_head_logits_body`: 1.5 MiB of VTCM at hidden
4096."""


@__llvm_metadata(`llvm.hexagon_hvx`)
def _scale_rows(
    rows_v: F32Ptr,
    begin: Int,
    end: Int,
    heads: Int,
    head_scale: Float32,
    dim_scale: Float32,
):
    """`row * head_scale * dim_scale` over whole 32-lane vectors, each product
    rounded to fp32 in that order, as `_index_weights_kernel` computes it."""
    for r in range(begin, end):
        for h in range(0, heads, 32):
            rows_v.unsafe_store[alignment=128](
                r * heads + h,
                rows_v.unsafe_load[width=32, alignment=128](r * heads + h)
                * F32x32(head_scale)
                * F32x32(dim_scale),
            )


@inline(.never)
def index_head_logits_body[
    num_cores: Int
](
    qs: F32Ptr,
    x: F16Ptr,
    weight: F16Ptr,
    tokens: Int,
    hidden: Int,
    heads: Int,
    head_scale: Float32,
    dim_scale: Float32,
):
    """`qs[t, h] = ((x[t] . weight[h]) * head_scale) * dim_scale` in fp32, from
    the fp16 activation `x [T, hidden]` and head weights `[heads, hidden]`.

    The two casts to fp32 the graph runs are exact, so widening in VTCM gives
    the router matmul the operands it gets from them; the dot is its
    `_router_tile`, and the scaling `_index_weights_kernel`'s. The result
    matches the three ops' to fp32 rounding, not bit for bit. Each NSP widens
    the weights once and takes a contiguous run of tokens. `heads` is a multiple of 32 and `hidden` of
    64. HVX threads compute and the DMA thread moves data; all of the core's
    threads meet the barriers.
    """
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS
    var cores = min(num_cores, Int(npu_num_cores()))
    var run = split_range(core, tokens, cores)
    if run[1] <= run[0]:
        return

    var vtcm = VTCMAllocator()
    var w32 = vtcm.alloc[Float32](heads * hidden)
    var w16 = vtcm.alloc[Float16](heads * hidden)
    var x16 = vtcm.alloc[Float16](_QS_TILE * hidden)
    var x32 = vtcm.alloc[Float32](_QS_TILE * hidden)
    var out_v = vtcm.alloc[Float32](_QS_TILE * heads)

    if tid == DMA_THREAD:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                tid,
                weight.unsafe_bitcast[UInt8](),
                heads * hidden * _F16,
                w16.unsafe_bitcast[UInt8](),
                0,
            )
        )
    sync_threads(tid)
    if is_compute:
        var vectors = split_range(
            Int(tid), heads * hidden // _F16_LANES, NUM_COMPUTE_THREADS
        )
        _widen_f16(w32, w16, vectors[0] * _F16_LANES, vectors[1] * _F16_LANES)
    sync_threads(tid)

    var t0 = run[0]
    while t0 < run[1]:
        var n = min(_QS_TILE, run[1] - t0)
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    x.unsafe_offset(t0 * hidden).unsafe_bitcast[UInt8](),
                    n * hidden * _F16,
                    x16.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_threads(tid)
        if is_compute:
            var vectors = split_range(
                Int(tid), n * hidden // _F16_LANES, NUM_COMPUTE_THREADS
            )
            _widen_f16(
                x32, x16, vectors[0] * _F16_LANES, vectors[1] * _F16_LANES
            )
        sync_threads(tid)
        if is_compute:
            var pairs = split_range(Int(tid), n * heads, NUM_COMPUTE_THREADS)
            _router_tile(x32, w32, out_v, hidden, heads, pairs[0], pairs[1])
        sync_threads(tid)
        if is_compute:
            var rows = split_range(Int(tid), n, NUM_COMPUTE_THREADS)
            _scale_rows(out_v, rows[0], rows[1], heads, head_scale, dim_scale)
        sync_threads(tid)
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    out_v.unsafe_bitcast[UInt8](),
                    n * heads * _F32,
                    qs.unsafe_offset(t0 * heads).unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_threads(tid)
        t0 += n


def index_head_logits_kernel[
    num_cores: Int
](
    qs: F32Ptr,
    x: F16Ptr,
    weight: F16Ptr,
    tokens: Int,
    hidden: Int,
    heads: Int,
    head_scale: Float32,
    dim_scale: Float32,
):
    """Launches `index_head_logits_body`."""
    index_head_logits_body[num_cores](
        qs, x, weight, tokens, hidden, heads, head_scale, dim_scale
    )


def glm53_index_head_logits[
    num_cores: Int = DRAGONFLY_NUM_CORES
](
    ctx: DeviceContext,
    qs: F32Ptr,
    x: F16Ptr,
    weight: F16Ptr,
    tokens: Int,
    hidden: Int,
    heads: Int,
    head_scale: Float32,
    dim_scale: Float32,
) raises:
    """Launches `index_head_logits_kernel` over `num_cores` NSPs."""
    if tokens == 0:
        return
    if heads % 32 != 0 or hidden % _F16_LANES != 0:
        raise Error(
            "index_head_logits: heads must be a multiple of 32 and hidden of ",
            _F16_LANES,
        )
    var f = ctx.compile_function[index_head_logits_kernel[num_cores]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        f,
        qs,
        x,
        weight,
        tokens,
        hidden,
        heads,
        head_scale,
        dim_scale,
    )


# ===----------------------------------------------------------------------=== #
# The indexer's `k_norm`.
# ===----------------------------------------------------------------------=== #

comptime _KN_TILE: Int = 128
"""Rows per tile of `index_k_norm_body`."""


@__llvm_metadata(`llvm.hexagon_hvx`)
def _narrow_f32(dst: F16Ptr, src: F32Ptr, begin: Int, end: Int):
    """`dst[i] = fp16(src[i])` for `i` in `[begin, end)`, whole 64-lane
    steps."""
    for i in range(begin, end, 64):
        dst.unsafe_store[width=64](
            i, src.unsafe_load[width=64](i).cast[DType.float16]()
        )


@inline(.never)
def index_k_norm_body[
    num_cores: Int
](output: F16Ptr, x: F16Ptr, gamma: F16Ptr, beta: F16Ptr, tokens: Int,):
    """The indexer's `k_norm` over `x [T, 128]` fp16: per row `fp16(layer_norm_f32(fp32(x)) * gamma + beta)`
    with the layer-norm kernel's own fp32 body (`_layer_norm`), the arithmetic
    of the decode stage `_indexer_small_stage` and of the graph's `k_norm`
    with its casts. Each NSP takes a contiguous run of rows in tiles of
    `_KN_TILE`; the compute threads split a tile's rows. All of the core's
    threads meet the barriers."""
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS
    var cores = min(num_cores, Int(npu_num_cores()))
    var run = split_range(core, tokens, cores)
    if run[1] <= run[0]:
        return

    var vtcm = VTCMAllocator()
    var x16 = vtcm.alloc[Float16](_KN_TILE * _D)
    var x32 = vtcm.alloc[Float32](_KN_TILE * _D)
    var o32 = vtcm.alloc[Float32](_KN_TILE * _D)
    var o16 = vtcm.alloc[Float16](_KN_TILE * _D)
    var g16 = vtcm.alloc[Float16](_D)
    var b16 = vtcm.alloc[Float16](_D)
    var g32 = vtcm.alloc[Float32](_D)
    var b32 = vtcm.alloc[Float32](_D)

    if tid == DMA_THREAD:
        var hg = DMAOps.submit_linear_copy(
            tid,
            gamma.unsafe_bitcast[UInt8](),
            _D * _F16,
            g16.unsafe_bitcast[UInt8](),
            0,
        )
        var hb = DMAOps.submit_linear_copy(
            tid,
            beta.unsafe_bitcast[UInt8](),
            _D * _F16,
            b16.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(hg)
        _ = DMAOps.wait(hb)
    sync_threads(tid)
    if Int(tid) == 0:
        _widen_f16(g32, g16, 0, _D)
        _widen_f16(b32, b16, 0, _D)
    sync_threads(tid)

    var t0 = run[0]
    while t0 < run[1]:
        var n = min(_KN_TILE, run[1] - t0)
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    x.unsafe_offset(t0 * _D).unsafe_bitcast[UInt8](),
                    n * _D * _F16,
                    x16.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_threads(tid)
        if is_compute:
            var vectors = split_range(
                Int(tid), n * _D // _F16_LANES, NUM_COMPUTE_THREADS
            )
            _widen_f16(
                x32, x16, vectors[0] * _F16_LANES, vectors[1] * _F16_LANES
            )
        sync_threads(tid)
        _layer_norm[DType.float32](
            o32, x32, g32, b32, n, _D, Float32(1e-5), tid
        )
        sync_threads(tid)
        if is_compute:
            var vectors = split_range(
                Int(tid), n * _D // 64, NUM_COMPUTE_THREADS
            )
            _narrow_f32(o16, o32, vectors[0] * 64, vectors[1] * 64)
        sync_threads(tid)
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    o16.unsafe_bitcast[UInt8](),
                    n * _D * _F16,
                    output.unsafe_offset(t0 * _D).unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_threads(tid)
        t0 += n


def index_k_norm_kernel[
    num_cores: Int
](output: F16Ptr, x: F16Ptr, gamma: F16Ptr, beta: F16Ptr, tokens: Int,):
    """Launches `index_k_norm_body`."""
    index_k_norm_body[num_cores](output, x, gamma, beta, tokens)


def glm53_index_k_norm[
    num_cores: Int = DRAGONFLY_NUM_CORES
](
    ctx: DeviceContext,
    output: F16Ptr,
    x: F16Ptr,
    gamma: F16Ptr,
    beta: F16Ptr,
    tokens: Int,
) raises:
    """Launches `index_k_norm_kernel` over `num_cores` NSPs."""
    if tokens == 0:
        return
    var f = ctx.compile_function[index_k_norm_kernel[num_cores]]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        f,
        output,
        x,
        gamma,
        beta,
        tokens,
    )


# ===----------------------------------------------------------------------=== #
# `[T, H, E] <-> [H, T, E]`.
# ===----------------------------------------------------------------------=== #

comptime _TR_TILE: Int = 128
"""Tokens per tile of `head_transpose_body`."""


@inline(.always)
def _tr_load[
    to_heads_major: Bool, pad: Int = 0
](
    tid: UInt32,
    src: F16Ptr,
    into: Pointer[UInt8, MutUnsafeAnyOrigin],
    item: Int,
    blocks: Int,
    tokens: Int,
    heads: Int,
    dim: Int,
) -> UInt32:
    """Starts tile `item`'s transfer into VTCM."""
    var h = item // blocks
    var t0 = (item % blocks) * _TR_TILE
    var n = min(_TR_TILE, tokens - t0)
    comptime if to_heads_major:
        return DMAOps.submit_2d_unsafe(
            tid,
            src.unsafe_offset((t0 * heads + h) * (dim + pad)).unsafe_bitcast[
                UInt8
            ](),
            into,
            UInt32(n),
            UInt32(dim * _F16),
            UInt32(dim * _F16),
            UInt32(heads * (dim + pad) * _F16),
            True,
            0,
        )
    else:
        return DMAOps.submit_linear_copy(
            tid,
            src.unsafe_offset((h * tokens + t0) * dim).unsafe_bitcast[UInt8](),
            n * dim * _F16,
            into,
            0,
        )


@inline(.always)
def _tr_store[
    to_heads_major: Bool, pad: Int = 0
](
    tid: UInt32,
    dst: F16Ptr,
    from_v: Pointer[UInt8, MutUnsafeAnyOrigin],
    item: Int,
    blocks: Int,
    tokens: Int,
    heads: Int,
    dim: Int,
) -> UInt32:
    """Starts tile `item`'s transfer out of VTCM."""
    var h = item // blocks
    var t0 = (item % blocks) * _TR_TILE
    var n = min(_TR_TILE, tokens - t0)
    comptime if to_heads_major:
        return DMAOps.submit_linear_copy(
            tid,
            from_v,
            n * dim * _F16,
            dst.unsafe_offset((h * tokens + t0) * dim).unsafe_bitcast[UInt8](),
            0,
        )
    else:
        return DMAOps.submit_2d_unsafe(
            tid,
            from_v,
            dst.unsafe_offset((t0 * heads + h) * (dim + pad)).unsafe_bitcast[
                UInt8
            ](),
            UInt32(n),
            UInt32(dim * _F16),
            UInt32(heads * (dim + pad) * _F16),
            UInt32(dim * _F16),
            True,
            0,
        )


@inline(.never)
def head_transpose_body[
    num_cores: Int, to_heads_major: Bool
](dst: F16Ptr, src: F16Ptr, tokens: Int, heads: Int, dim: Int,):
    """`[T, H, E]` to `[H, T, E]` (or back) fp16: the `ops.transpose` copies
    the graph puts around the absorb products. Pure data movement: each
    (head, token tile) is a strided 2-D DMA into VTCM and a linear one out
    (or the reverse), double buffered on each NSP's DMA thread. Row strides
    `heads * dim * 2` must fit the 16-bit 2-D stride field (the host launcher
    checks)."""
    _head_transpose[num_cores, to_heads_major, 0](dst, src, tokens, heads, dim)


@inline(.never)
def head_transpose_pad_body[
    num_cores: Int, to_heads_major: Bool, pad: Int
](dst: F16Ptr, src: F16Ptr, tokens: Int, heads: Int, dim: Int,):
    """`head_transpose_body` with `[T, H, dim + pad]` rows on the tokens-major
    side, of which the leading `dim` columns move: an MLA head's nope part out
    of `q`, or the latent part into the absorbed `q` beside its rope part."""
    _head_transpose[num_cores, to_heads_major, pad](
        dst, src, tokens, heads, dim
    )


@always_inline
def _head_transpose[
    num_cores: Int, to_heads_major: Bool, pad: Int
](dst: F16Ptr, src: F16Ptr, tokens: Int, heads: Int, dim: Int,):
    var tid = UInt32(npu_thread_idx())
    if tid != DMA_THREAD:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())
    if core >= cores:
        return
    var blocks = ceildiv(tokens, _TR_TILE)
    var mine = split_range(core, heads * blocks, cores)
    if mine[1] <= mine[0]:
        return

    var vtcm = VTCMAllocator()
    var buf = vtcm.alloc[Float16](2 * _TR_TILE * dim)
    var slots = StaticTuple[Pointer[UInt8, MutUnsafeAnyOrigin], 2](
        buf.unsafe_bitcast[UInt8](),
        buf.unsafe_offset(_TR_TILE * dim).unsafe_bitcast[UInt8](),
    )
    var pending = _tr_load[to_heads_major, pad](
        tid, src, slots[0], mine[0], blocks, tokens, heads, dim
    )
    for item in range(mine[0], mine[1]):
        var slot = (item - mine[0]) % 2
        _ = DMAOps.wait(pending)
        var out = _tr_store[to_heads_major, pad](
            tid, dst, slots[slot], item, blocks, tokens, heads, dim
        )
        if item + 1 < mine[1]:
            pending = _tr_load[to_heads_major, pad](
                tid, src, slots[1 - slot], item + 1, blocks, tokens, heads, dim
            )
        _ = DMAOps.wait(out)


def head_transpose_kernel[
    num_cores: Int, to_heads_major: Bool
](dst: F16Ptr, src: F16Ptr, tokens: Int, heads: Int, dim: Int):
    """Launches `head_transpose_body`."""
    head_transpose_body[num_cores, to_heads_major](dst, src, tokens, heads, dim)


def glm53_head_transpose[
    to_heads_major: Bool, num_cores: Int = DRAGONFLY_NUM_CORES
](
    ctx: DeviceContext,
    dst: F16Ptr,
    src: F16Ptr,
    tokens: Int,
    heads: Int,
    dim: Int,
) raises:
    """Launches `head_transpose_kernel` over `num_cores` NSPs."""
    if tokens == 0:
        return
    if heads * dim * _F16 > 65535:
        raise Error(
            "head_transpose: a ",
            heads * dim * _F16,
            "-byte row stride does not fit the 2-D DMA's 16-bit field",
        )
    var f = ctx.compile_function[
        head_transpose_kernel[num_cores, to_heads_major]
    ]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        f,
        dst,
        src,
        tokens,
        heads,
        dim,
    )
