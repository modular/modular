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
"""Decode attention block over MXFP6 projections with fused launch groups.

The rank-parallel path composes projections, per-head norm, RoPE, paged KV
store, attention and the collective. Multi-row batches that fit one Crouton
tile use HMX projections. Other shapes use the existing decode or prefill
attention paths.

This buys launch count, not arithmetic: every dispatch carries a submission
and a device-side teardown that does not overlap kernel execution, whereas the
`global_barrier` between two composed steps costs a fraction of that.

The composed steps, in order:

1. `rms_norm_fused_residual_scale_norm_kernel` -- the layer-boundary norm pair
   (`post_ffn_norm -> +residual -> *layer_scalar -> next input_layernorm`)
2. `gemv_mxfp6_kernel` -- qkv projection: normed [e] -> qkv [combined]
3. `rope_norm_split_store_decode_kernel` -- per-head Q/K/V RMS-norm, RoPE, and
   the paged K/V store
4. `_fa_decode_paged_step` -- paged decode attention over the whole cache
5. `gemv_mxfp6_kernel` -- output projection: attn heads [q_dim] -> out [e]

Every composed step is `@inline(.never)` (a separate device function call), NOT
inlined into this top kernel. That is load-bearing: inlining a composed chain
into one kernel hangs on this target (the rule documented in
`fused_post_mha.mojo`, on `matmul_universal_combined_kernel`, and on
`_dec_qk_packed_full` in the decode attention kernel itself).

Barrier discipline. Every `global_barrier` sits at the top level of a
composition body -- never inside an `if` or a loop -- so every core and thread
executes the same number of them. Steps 2-5 early-return on some threads or
cores (the gemv on thread 4 and on threads with no row-tile, the attention on
cores that got no head), but those returns are *inside* the composed step:
control comes back and reaches the next barrier. No step is entered
conditionally.

`e`, the feed-forward and projection widths, and the sequence dimensions stay
runtime arguments. `head_dim`, `n_heads`, `n_kv_heads`, `page_size` and
`local_window` are compile-time because the decode attention kernel requires
them so; the registration switches on the runtime shapes and binds one
instantiation per attention geometry.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext, Dim
from std.math import ceildiv
from std.sys import size_of

from .fused_batch_mxfp6 import (
    batch_crouton_pack,
    batch_crouton_unpack,
    batch_crouton_matmul,
    batch_crouton_clear,
    batch_rm_allreduce,
)
from .tile.batch_crouton import (
    BATCH_CROUTON_ROWS,
    batch_crouton_load_row,
    batch_crouton_store_row,
)

from qaic_max import NPUExecutionConfiguration
from qaic_max.host.qaic import (
    _enqueue_function_non_device_passable,
    qaic_launch,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAIC_DEV_BUF_RESIDENT_KEEP,
    QAicBufferDescriptor,
    QAicJitScalarArg,
    qaic_get_jit_buffer,
)

from qaic_max.dma import DMAPointer
from qaic_max.mapping import DeferredBuffer
from qaic_max.qshim import INVALID_UDMA_HANDLE, qshim_get_base_vtcm_addr
from qaic_max.target import (
    is_hvx,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
    NPU_ALL_THREADS,
)

from ._device import DRAGONFLY
from .fused_gemv_allreduce import _allreduce_1stage_rank, _allreduce_2stage_rank
from .qshmem_allreduce import (
    QSHMEM_ALLREDUCE_MAX_ELEMS,
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_TCM_BUF_BYTES,
    _ar_active,
    _ar_desc,
    _ar_region_descs,
    _ar_require_ranks,
    _ar_sync_header_nbytes,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_1stage_kernel,
)

from .attention.fa_decode_hvx_ragged_paged import (
    _FA_PAGED_DEC_MAX_BATCH,
    _FA_PAGED_DEC_MAX_LUT_PAGES_PER_SEQ,
    FA_DECODE_LOAD_THREAD_ID,
    FA_DECODE_NUM_HVX,
    fa_decode_hvx_ragged_paged,
)
from .attention.fa_decode_hvx_ragged_paged_quantised import (
    fa_decode_hvx_ragged_paged_fp8,
)
from .attention._mha_per_tile import (
    check_fa_paged_table,
    fa_paged_max_batch,
    fa_paged_max_lut_pages_per_seq,
    fa_paged_table_fits,
)
from .attention.mha_ragged_paged import (
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
    flash_attention_ragged_paged_deferred,
)
from .gemv_mxfp6 import (
    MXFP6_GEMV_WIN_CHUNKS,
    gemv_mxfp6_early_kernel,
    gemv_mxfp6_kernel,
    gemv_mxfp6_store_kernel,
)
from .matmul.epilogue import plain_store
from .matmul.adapter import matmul
from .mxfp6 import (
    MXFP6_BLOCK_SIZE,
    MXFP6_NUM_BYTES_PER_CHUNK,
    MXFP6_NUM_ELEMENTS_PER_CHUNK,
)
from .rms_norm import (
    rms_norm_fused_residual_scale_norm,
    rms_norm_fused_residual_scale_norm_kernel,
    rms_norm_impl,
)
from .kv_cache.deferred import (
    KVBlockMapping,
    KVCacheArg,
    deferred_kv_blocks,
    dma_kv_store_row,
)
from .rope_split_store import (
    VW,
    _INT8_KV_PERCHAN,
    _INT8_KV_PERHEAD,
    _MAX_HEAD_DIM,
    _apply_rms,
    _batch_of,
    _copy_vec,
    mxint8_block,
    _quant_store_i8_mxblock,
    _rms_inv,
    _rms_norm_head,
    _rope_one_head,
    rope_norm_split_store_paged_ragged_npu,
)
from .utils import global_barrier, DRAGONFLY_NUM_CORES

comptime _NUM_COMPUTE_THREADS: Int = num_hvx_threads()

# Native K-elements one chunk covers: it holds `MXFP6_NUM_ELEMENTS_PER_CHUNK`
# values spread across a `MXFP6_BLOCK_SIZE`-row tile.
comptime _CHUNK_K = MXFP6_NUM_ELEMENTS_PER_CHUNK // MXFP6_BLOCK_SIZE


def _grid_bytes(out_dim: Int, in_dim: Int) -> Int:
    """Byte count of the checkpoint MXFP6 grid for an `[out_dim, in_dim]` weight.
    """
    return (
        ceildiv(out_dim, MXFP6_BLOCK_SIZE)
        * ceildiv(in_dim, _CHUNK_K)
        * Int(MXFP6_NUM_BYTES_PER_CHUNK)
    )


# ===-----------------------------------------------------------------------===#
# Step 3: composable per-head norm + RoPE + paged KV store
# ===-----------------------------------------------------------------------===#


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _load_crouton_head[
    dtype: DType, //
](
    src: ImmPointer[Scalar[dtype], _],
    dst: MutPointer[Scalar[dtype], _],
    row: Int,
    col: Int,
    size: Int,
):
    for offset in range(0, size, 64):
        dst.unsafe_store[width=64](
            offset, batch_crouton_load_row(src, row, col + offset)
        )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _store_crouton_head[
    dtype: DType, //
](
    dst: MutPointer[Scalar[dtype], _],
    src: ImmPointer[Scalar[dtype], _],
    row: Int,
    col: Int,
    size: Int,
):
    for offset in range(0, size, 64):
        batch_crouton_store_row(
            dst, row, col + offset, src.unsafe_load[width=64](offset)
        )


@inline(.never)
def rope_norm_split_store_decode_kernel[
    dtype: DType,
    freq_dtype: DType,
    //,
    num_cores: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    mx_block: Int,
    cache_is_int8: Bool = False,
    store_k: Bool = True,
    store_v: Bool = True,
    crouton_io: Bool = False,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    q_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    freqs: Pointer[Scalar[freq_dtype], MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, deferred_kv, dma_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    k_gamma: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    batch_size: Int,
    q_dim: Int,
    combined_dim: Int,
    head_size: Int,
    num_kv_heads: Int,
    num_layers: Int,
    page_size: Int,
    lut_stride: Int,
    layer_idx: Int,
    eps: Float32,
):
    """`kv_cache.rope_split_store.ragged.paged.with_qk_norm`, callable from a kernel.

    The registered op runs this same body as an `elementwise[target="gpu"]`
    launch over a `(total_seq_len, num_q_heads)` domain, which is a launch and
    so cannot be composed. This is that body with its own work deal: the
    work-items are independent -- each writes its own `q_out` head and, for the
    first `num_kv_heads` of a token, its own paged K/V slots -- so any deal
    reproduces the launch bit for bit.

    `cache_is_int8` selects the per-block MXINT8 quantized store that the
    `.scaled` registration binds, writing the per-(token, head, D/mx_block)
    absmax scales to `kv_scales`. The int8 KV cache is the serving default, so
    both formats are covered here rather than only the one the timing harness
    happens to run. The frozen per-head and per-channel A/B selectors are not
    covered: both ship `False`, and a fused op must not silently take a
    different quantization from the op-by-op chain it replaces -- the
    registration refuses to emit instead.

    The items are ordered with every K/V item first, then the Q-only items, and
    go round robin to cores before threads, so every thread and every core gets
    an equal share of the K/V items, which cost more than a Q-only item. A
    round robin in token-then-head order would not: when its stride is a
    multiple of the head count, each thread sees the same head on every turn,
    and the K/V work falls on a few threads, or on a few whole cores. Odd
    threads take their items from the end, so they start on Q-only items while
    even threads start on K/V items: decode K/V stores slow down when many run
    at once across the chip. For one token the order is the plain head order,
    so item `i` lands on core `i % num_cores`, and every core gets an item
    before any core gets a second one.

    Runs on the four HVX threads only. The DMA thread returns immediately and
    rejoins at the caller's following `global_barrier`; that is a rendezvous,
    matching what the elementwise launcher does by reserving thread 4 (its bulk
    HVX loop must not land on the DMA thread).

    `deferred_kv` passes the cache as a `DeferredBuffer` the kernel maps
    block by block (fp16 only; the int8 quantized stores stay on the pointer
    path).
    """
    comptime assert not (deferred_kv and dma_kv), (
        "rope_norm_split_store_decode_kernel: deferred_kv and dma_kv are"
        " exclusive"
    )
    comptime if deferred_kv or dma_kv:
        comptime assert (
            dtype == .float16 and not cache_is_int8
        ), "rope_norm_split_store_decode_kernel: deferred/DMA KV is fp16 only"
    # This thread's mapping state: one block mapped at a time, replaced when
    # an item writes a different block, dropped before the thread finishes.
    # Read only in deferred mode; on the pointer path it stays empty and
    # optimizes away.
    var mapping = KVBlockMapping[dtype]()

    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())

    var num_q_heads = q_dim // head_size
    var total_items = total_seq_len * num_q_heads

    var kv_row = num_kv_heads * head_size
    var k_col0 = q_dim
    var v_col0 = q_dim + kv_row

    var blk_stride0 = 2 * num_layers * page_size * kv_row
    var layer_off = layer_idx * page_size * kv_row
    var kv_stride = num_layers * page_size * kv_row
    var k_kv_off = layer_off
    var v_kv_off = kv_stride + layer_off

    # MXINT8 scale-buffer strides: the `kv_blocks` paged layout with the head
    # dim replaced by the per-head block count. Dead when the cache is fp16.
    var sb = head_size // mx_block if cache_is_int8 else 0
    var scale_kvrow = num_kv_heads * sb
    var scale_blk0 = 2 * num_layers * page_size * scale_kvrow
    var scale_k_off0 = layer_idx * page_size * scale_kvrow
    var scale_v_off0 = (
        num_layers * page_size * scale_kvrow
        + layer_idx * page_size * scale_kvrow
    )

    # One head of normalized values, reused across this worker's items: every
    # helper below fills `[0, head_size)` before anything reads it.
    var nrm = Array[Scalar[dtype], _MAX_HEAD_DIM](uninitialized=True)
    var sp = nrm.unsafe_ptr().as_unsafe_any_origin()
    comptime if dma_kv:
        # The K/V rows leave by DMA, so this worker builds them in its own
        # VTCM row: the step runs between global barriers and holds nothing
        # else in VTCM.
        sp = (
            qshim_get_base_vtcm_addr()
            .as_unsafe_any_origin()
            .unsafe_offset(thread_id * _MAX_HEAD_DIM * size_of[Scalar[dtype]]())
            .unsafe_bitcast[Scalar[dtype]]()
        )

    var head_scratch = Array[Scalar[dtype], _MAX_HEAD_DIM](uninitialized=True)
    var hp = head_scratch.unsafe_ptr().as_unsafe_any_origin()

    var kv_items = total_seq_len * num_kv_heads
    var q_only_heads = num_q_heads - num_kv_heads
    var first = nsp_id + num_cores * thread_id
    var stride = num_cores * _NUM_COMPUTE_THREADS
    var count = (
        ceildiv(total_items - first, stride) if first < total_items else 0
    )
    var backward = thread_id % 2 == 1
    for k in range(count):
        var item = first + ((count - 1 - k) if backward else k) * stride
        var token: Int
        var head: Int
        if item < kv_items:
            token = item // num_kv_heads
            head = item - token * num_kv_heads
        else:
            # Only reached when num_q_heads > num_kv_heads, so q_only_heads > 0.
            var j = item - kv_items
            token = j // q_only_heads
            head = num_kv_heads + (j - token * q_only_heads)

        var bi = _batch_of(row_offsets, batch_size, token)
        var ti = token - Int(row_offsets.unsafe_offset(bi)[])
        var pos = Int(cache_lengths.unsafe_offset(bi)[]) + ti
        var freq_row = pos * head_size

        # Q region: norm (q_gamma) -> RoPE -> q_out (every work-item).
        var q_src = token * combined_dim + head * head_size
        var q_dst = token * q_dim + head * head_size
        var q_input = qkv
        comptime if crouton_io:
            _load_crouton_head(qkv, hp, token, head * head_size, head_size)
            q_input = hp
            q_src = 0
        _rms_norm_head(q_input, q_src, q_gamma, True, head_size, eps, sp)
        comptime if crouton_io:
            _rope_one_head[interleaved=interleaved, W=VW](
                sp, 0, hp, 0, freqs, freq_row, head_size, head_size
            )
            _store_crouton_head(q_out, hp, token, head * head_size, head_size)
        else:
            _rope_one_head[interleaved=interleaved, W=VW](
                sp, 0, q_out, q_dst, freqs, freq_row, head_size, head_size
            )

        # KV region: the first num_kv_heads work-items also norm+store K and V.
        if head < num_kv_heads:
            var lut_block, tok_in_block = divmod(pos, page_size)
            var block_idx = Int(
                lookup_table.unsafe_offset(bi * lut_stride + lut_block)[]
            )
            var cache: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]
            var row_off: Int
            # DMA-KV only: the pool and the block's 64-bit element offset.
            var dma_pool = DMAPointer[Scalar[dtype]](jit_ptr=0)
            var block_elem_off = UInt64(0)
            comptime if dma_kv:
                # No NSP pointer reaches the pool: the rows are stored by DMA
                # to the block's offset plus the in-block offset.
                cache = Pointer[
                    Scalar[dtype], MutUnsafeAnyOrigin
                ].unsafe_dangling()
                row_off = tok_in_block * kv_row + head * head_size
                dma_pool = kv_blocks
                block_elem_off = UInt64(block_idx) * UInt64(blk_stride0)
            elif deferred_kv:
                # The store address is the mapped block's address plus the
                # in-block offset (layer offset + token row + head).
                cache = mapping.block(kv_blocks, block_idx, blk_stride0)
                row_off = tok_in_block * kv_row + head * head_size
            else:
                cache = kv_blocks
                row_off = (
                    block_idx * blk_stride0
                    + tok_in_block * kv_row
                    + head * head_size
                )

            var k_src = token * combined_dim + k_col0 + head * head_size
            var k_input = qkv
            comptime if crouton_io:
                _load_crouton_head(
                    qkv, hp, token, k_col0 + head * head_size, head_size
                )
                k_input = hp
                k_src = 0
            var k_dst = k_kv_off + row_off
            var v_dst = v_kv_off + row_off

            # The int8 view of the cache, for the quantized stores. The
            # deferred path is fp16-only, so they are compiled out there.
            var blocks_i8 = cache.unsafe_bitcast[Int8]()

            # The int8 scale-ring offsets, kept off the deferred
            # instantiation (fp16 only) so no block-offset product is
            # computed there.
            var k_scale_off = 0
            var v_scale_off = 0
            comptime if not deferred_kv and not dma_kv:
                var scale_row_off = (
                    block_idx * scale_blk0
                    + tok_in_block * scale_kvrow
                    + head * sb
                )
                k_scale_off = scale_k_off0 + scale_row_off
                v_scale_off = scale_v_off0 + scale_row_off

            @inline(.always)
            @__allow_legacy_any_origin_fields
            def _store_v(off: Int, scale_off: Int) {imm}:
                comptime if cache_is_int8:
                    _quant_store_i8_mxblock[BS=mx_block](
                        sp, 0, blocks_i8, off, kv_scales, scale_off, head_size
                    )
                elif dma_kv:
                    dma_kv_store_row(
                        sp, dma_pool, block_elem_off + UInt64(off), head_size
                    )
                else:
                    _copy_vec[W=VW](sp, 0, cache, off, head_size)

            @inline(.always)
            @__allow_legacy_any_origin_fields
            def _rope_store_k(off: Int, scale_off: Int) {imm}:
                comptime if cache_is_int8:
                    # RoPE in place in the fp16 scratch, then quantize.
                    _rope_one_head[interleaved=interleaved, W=VW](
                        sp, 0, sp, 0, freqs, freq_row, head_size, head_size
                    )
                    _quant_store_i8_mxblock[BS=mx_block](
                        sp, 0, blocks_i8, off, kv_scales, scale_off, head_size
                    )
                elif dma_kv:
                    _rope_one_head[interleaved=interleaved, W=VW](
                        sp, 0, sp, 0, freqs, freq_row, head_size, head_size
                    )
                    dma_kv_store_row(
                        sp, dma_pool, block_elem_off + UInt64(off), head_size
                    )
                else:
                    _rope_one_head[interleaved=interleaved, W=VW](
                        sp,
                        0,
                        cache,
                        off,
                        freqs,
                        freq_row,
                        head_size,
                        head_size,
                    )

            comptime if k_eq_v:
                # V reuses the K projection (`qkv` is `[q|k]`, no V region), so
                # K and V normalize the SAME head; `inv_rms` is gamma-independent
                # and is computed once, exactly as the registered op does.
                var inv = _rms_inv(k_input, k_src, head_size, eps)
                comptime if store_v:
                    _apply_rms(
                        k_input, k_src, inv, k_gamma, False, head_size, sp
                    )
                    _store_v(v_dst, v_scale_off)
                comptime if store_k:
                    _apply_rms(
                        k_input, k_src, inv, k_gamma, True, head_size, sp
                    )
                    _rope_store_k(k_dst, k_scale_off)
            else:
                comptime if store_k:
                    _rms_norm_head(
                        k_input, k_src, k_gamma, True, head_size, eps, sp
                    )
                    _rope_store_k(k_dst, k_scale_off)
                comptime if store_v:
                    var v_src = token * combined_dim + v_col0 + head * head_size
                    var v_input = qkv
                    comptime if crouton_io:
                        _load_crouton_head(
                            qkv, hp, token, v_col0 + head * head_size, head_size
                        )
                        v_input = hp
                        v_src = 0
                    _rms_norm_head(
                        v_input, v_src, k_gamma, False, head_size, eps, sp
                    )
                    _store_v(v_dst, v_scale_off)


# ===-----------------------------------------------------------------------===#
# Step 4: composable paged decode attention
# ===-----------------------------------------------------------------------===#


@inline(.never)
def _fa_decode_paged_step[
    dtype: DType,
    //,
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    cache_is_int8: Bool = False,
    mx_block: Int = mxint8_block[head_dim](),
    crouton_io: Bool = False,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    q: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[dtype, deferred_kv, dma_kv],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Scalar[dtype],
):
    """`@inline(.never)` boundary around the decode attention body.

    Both decode attention kernels are `@inline(.always)` so that their per-(batch,
    head, tile) loop nest folds into whatever kernel launches them. Folding that
    nest into a composition instead is the exact frame-bloat the decode kernel's
    own `_dec_qk_packed_full` documents as hanging the device, so the
    composition enters it through a frame of its own.

    `cache_is_int8` picks the per-block MXINT8 read, matching what
    `attention.mha.ragged.paged.scaled` binds: a native widen followed by the
    per-block scale multiply, with the fold scales left at 1.0.
    """
    comptime assert not (
        (deferred_kv or dma_kv) and cache_is_int8
    ), "_fa_decode_paged_step: deferred/DMA KV is fp16 only"
    comptime if deferred_kv or dma_kv:
        fa_decode_hvx_ragged_paged[
            dtype=dtype,
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            num_hvx_threads=FA_DECODE_NUM_HVX,
            load_thread_id=FA_DECODE_LOAD_THREAD_ID,
            crouton_io=crouton_io,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ](
            q,
            kv_blocks,
            output,
            q_offsets,
            cache_lengths,
            kv_lookup_table,
            max_pages_per_seq,
            num_layers,
            layer_idx,
            batch_size,
            scale,
            # Never read: `has_sink` and `instrumented` are off here.
            Pointer[Scalar[dtype], MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
        )
    else:
        var kv_p = kv_blocks
        comptime if cache_is_int8:
            fa_decode_hvx_ragged_paged_fp8[
                num_cores=num_cores,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                num_hvx_threads=FA_DECODE_NUM_HVX,
                load_thread_id=FA_DECODE_LOAD_THREAD_ID,
                kv_is_mxint8=True,
                mx_block=mx_block,
                crouton_io=crouton_io,
            ](
                q,
                kv_p.unsafe_bitcast[UInt8](),
                output,
                q_offsets,
                cache_lengths,
                kv_lookup_table,
                max_pages_per_seq,
                num_layers,
                layer_idx,
                batch_size,
                scale,
                # The E4M3UZ table is unused on this path, but every pointer
                # argument still has to name a live buffer, so the cache
                # stands in.
                kv_p.unsafe_bitcast[Float16](),
                Float32(1.0),
                Float32(1.0),
                kv_scales,
            )
        else:
            fa_decode_hvx_ragged_paged[
                num_cores=num_cores,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                num_hvx_threads=FA_DECODE_NUM_HVX,
                load_thread_id=FA_DECODE_LOAD_THREAD_ID,
                crouton_io=crouton_io,
            ](
                q,
                kv_p,
                output,
                q_offsets,
                cache_lengths,
                kv_lookup_table,
                max_pages_per_seq,
                num_layers,
                layer_idx,
                batch_size,
                scale,
            )


# ===-----------------------------------------------------------------------===#
# The compositions
# ===-----------------------------------------------------------------------===#


@inline(.never)
def fused_attn_mxfp6_decode_body[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool = False,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    early_qkv: Bool = False,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: DMAPointer[Float16, _],
    qkv_w: DMAPointer[UInt8, _],
    o_w: DMAPointer[UInt8, _],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[DType.float16, deferred_kv, dma_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads_out: Pointer[Float16, MutUnsafeAnyOrigin],
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    qkv_first: UInt32 = INVALID_UDMA_HANDLE,
):
    """`output = o_proj(attention(rope(qkv_proj(normed))))` for one token.

    o_proj, the last phase, is ended by the caller. With `early_qkv` the qkv
    projection deals its first round as `gemv_mxfp6_issue_first` does,
    `qkv_first` being this worker's handle from it.

    `deferred_kv` passes the cache as a `DeferredBuffer` the kernel maps
    block by block (fp16 only).

    Args:
        output: Attention output before the collective, shape [e].
        normed: Attention input (already normed), fp16, shape [e]. Read
            only by DMA, as are the two weights.
        qkv_w: MXFP6 grid of the stacked qkv weight, N = combined, K = e.
        o_w: MXFP6 grid of the output-projection weight, N = e, K = q_dim.
        freqs: RoPE cos/sin table.
        row_offsets: Ragged token offsets, `batch_size + 1` entries.
        cache_lengths: Per-sequence cached token count.
        kv_blocks: Paged K/V cache for this layer's pool.
        lookup_table: Per-sequence page table.
        q_gamma: Per-head Q RMS-norm gamma, shape [head_dim].
        k_gamma: Per-head K RMS-norm gamma, shape [head_dim].
        kv_scales: Paged per-block dequant scales, written by the store and
            read by the attention. Only touched when the cache is int8.
        qkv: Scratch for the qkv projection, shape [combined].
        xq: Scratch for the roped Q, shape [q_dim].
        heads_out: Scratch for the attention output, shape [q_dim].
        e: Hidden size.
        batch_size: Number of sequences.
        num_layers: Layers in this attention pool's cache.
        max_pages_per_seq: Page-table row stride.
        layer_idx: This layer's index within its pool.
        qk_norm_eps: Epsilon of the per-head Q/K/V norm.
        scale: Softmax scale.
        qkv_first: This worker's `gemv_mxfp6_issue_first` handle, with
            `early_qkv`.
    """
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime combined = q_dim + kv_dim if k_eq_v else q_dim + 2 * kv_dim

    comptime if early_qkv:
        gemv_mxfp6_early_kernel[num_cores, win_chunks](
            qkv, normed, qkv_w, e, combined, qkv_first
        )
    else:
        gemv_mxfp6_store_kernel[num_cores, win_chunks](
            plain_store(qkv, 1, combined), normed, qkv_w, e, combined
        )
    global_barrier[num_cores]()

    rope_norm_split_store_decode_kernel[
        num_cores=num_cores,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ](
        xq,
        qkv,
        freqs,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        q_gamma,
        k_gamma,
        kv_scales,
        batch_size,
        batch_size,
        q_dim,
        combined,
        head_dim,
        n_kv_heads,
        num_layers,
        page_size,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
    )
    global_barrier[num_cores]()

    _fa_decode_paged_step[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ](
        xq,
        kv_blocks,
        heads_out,
        row_offsets,
        cache_lengths,
        lookup_table,
        kv_scales,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
        scale,
    )
    global_barrier[num_cores]()

    gemv_mxfp6_store_kernel[num_cores, win_chunks](
        plain_store(output, 1, e), heads_out, o_w, q_dim, e
    )


@inline(.never)
def fused_attn_mxfp6_decode_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool = False,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[DType.float16, deferred_kv, dma_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads_out: Pointer[Float16, MutUnsafeAnyOrigin],
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
):
    """Launches `fused_attn_mxfp6_decode_body`; its docstring describes the
    arguments."""
    fused_attn_mxfp6_decode_body[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ](
        output,
        normed,
        qkv_w,
        o_w,
        freqs,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        q_gamma,
        k_gamma,
        kv_scales,
        qkv,
        xq,
        heads_out,
        e,
        batch_size,
        num_layers,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
        scale,
    )


@inline(.never)
def fused_attn_mxfp6_decode_allreduce_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool = False,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
    with_allreduce: Bool = True,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[DType.float16, deferred_kv, dma_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads_out: Pointer[Float16, MutUnsafeAnyOrigin],
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """The attention block, then its allreduce in place on `output`.

    Same gating as `gemv_allreduce_kernel`: the block wants every thread, the
    collective exactly the HVX threads of core 0. `deferred_kv` passes the
    cache as a `DeferredBuffer`. Without `with_allreduce` (one rank) the
    collective regions go unread; the deferred launch always has ranks.
    """
    fused_attn_mxfp6_decode_kernel[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ](
        output,
        normed,
        qkv_w,
        o_w,
        freqs,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        q_gamma,
        k_gamma,
        kv_scales,
        qkv,
        xq,
        heads_out,
        e,
        batch_size,
        num_layers,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
        scale,
    )

    global_barrier[num_cores]()

    comptime if with_allreduce:
        if (
            Int(npu_core_idx()) == 0
            and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
        ):
            qshmem_allreduce_1stage_kernel[.float16](
                output.as_unsafe_any_origin(),
                output.as_unsafe_any_origin(),
                data,
                tcm,
                signals,
            )

        global_barrier[num_cores]()


@inline(.never)
def fused_attn_mxfp6_batch_body[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool = False,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    with_norm: Bool = False,
    with_pre_norm: Bool = False,
    with_allreduce: Bool = True,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    pre_norm_input: Pointer[Float16, MutUnsafeAnyOrigin],
    pre_norm_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: DMAPointer[UInt8, _],
    o_w: DMAPointer[UInt8, _],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[DType.float16, deferred_kv, dma_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads_out: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_in: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    epsilon1: Float32,
    epsilon2: Float32,
    epsilon_in: Float32,
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
    rows: Int,
    workspace: MutPointer[Float16, MutUnsafeAnyOrigin],
):
    """Composes Crouton attention with row-major reduction and post-norm.

    The two weights are read only by DMA. Without `with_allreduce` the
    output is this rank's partial sum, and the caller runs the collective
    (one rank has none).

    `deferred_kv` passes the cache as a `DeferredBuffer` the launch maps
    none of: the RoPE store maps each block it writes and the attention's
    load thread maps the runs of blocks it reads (fp16 only).
    """
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime combined = q_dim + kv_dim if k_eq_v else q_dim + 2 * kv_dim
    comptime if deferred_kv or dma_kv:
        comptime assert (
            not cache_is_int8
        ), "fused_attn_mxfp6_batch_body: deferred/DMA KV is fp16 only"
    var hvx = is_hvx(npu_thread_idx())
    var thread_id = UInt32(npu_thread_idx())
    var a = workspace
    var b = a.unsafe_offset(BATCH_CROUTON_ROWS * max(e, q_dim))
    var c = b.unsafe_offset(BATCH_CROUTON_ROWS * max(e, combined))
    comptime if with_pre_norm:
        rms_norm_impl[num_cores=num_cores, multiply_before_cast=True](
            pre_norm_input,
            normed,
            pre_norm_gamma,
            rows,
            e,
            epsilon_in,
            Float16(0),
        )
        global_barrier[num_cores]()
    if hvx:
        batch_crouton_pack[num_cores](a, normed, rows, e)
    global_barrier[num_cores]()
    batch_crouton_matmul[num_cores,](b, a, qkv_w, e, combined)
    global_barrier[num_cores]()
    if hvx:
        batch_crouton_unpack[num_cores](b, qkv, rows, combined)
    if hvx:
        batch_crouton_clear[num_cores](a, q_dim)
    rope_norm_split_store_decode_kernel[
        num_cores=num_cores,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        mx_block=mx_block,
        cache_is_int8=cache_is_int8,
        crouton_io=True,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ](
        c,
        b,
        freqs,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        q_gamma,
        k_gamma,
        kv_scales,
        rows,
        batch_size,
        q_dim,
        combined,
        head_dim,
        n_kv_heads,
        num_layers,
        page_size,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
    )
    global_barrier[num_cores]()
    _fa_decode_paged_step[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        crouton_io=True,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ](
        c,
        kv_blocks,
        a,
        row_offsets,
        cache_lengths,
        lookup_table,
        kv_scales,
        max_pages_per_seq,
        num_layers,
        UInt32(layer_idx),
        batch_size,
        scale,
    )
    global_barrier[num_cores]()
    if hvx:
        batch_crouton_unpack[num_cores](c, xq, rows, q_dim)
    if hvx:
        batch_crouton_unpack[num_cores](a, heads_out, rows, q_dim)
    global_barrier[num_cores]()
    batch_crouton_matmul[num_cores,](c, a, o_w, q_dim, e)
    global_barrier[num_cores]()
    if hvx:
        batch_crouton_unpack[num_cores](c, output, rows, e)
    comptime if with_allreduce:
        batch_rm_allreduce[num_cores,](output, rows, e, data, tcm, signals)
    else:
        # The folded norm reads rows that other cores unpacked.
        comptime if with_norm:
            global_barrier[num_cores]()
    comptime if with_norm:
        rms_norm_fused_residual_scale_norm_kernel[num_cores=num_cores](
            ffn_in,
            residual_out,
            output,
            residual_in,
            gamma1,
            gamma2,
            layer_scalar,
            rows,
            e,
            epsilon1,
            epsilon2,
            Float16(0),
            Float16(0),
        )
        global_barrier[num_cores]()


@inline(.never)
def fused_attn_mxfp6_batch_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool = False,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    with_norm: Bool = False,
    with_pre_norm: Bool = False,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
    with_allreduce: Bool = True,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    pre_norm_input: Pointer[Float16, MutUnsafeAnyOrigin],
    pre_norm_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[DType.float16, deferred_kv, dma_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads_out: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_in: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    epsilon1: Float32,
    epsilon2: Float32,
    epsilon_in: Float32,
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
    rows: Int,
    workspace: MutPointer[Float16, MutUnsafeAnyOrigin],
):
    """Composes Crouton attention with row-major reduction and post-norm.

    Without `with_allreduce` (one rank) the collective regions go unread.
    """
    fused_attn_mxfp6_batch_body[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
        with_norm=with_norm,
        with_pre_norm=with_pre_norm,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
        with_allreduce=with_allreduce,
    ](
        output,
        normed,
        pre_norm_input,
        pre_norm_gamma,
        qkv_w,
        o_w,
        freqs,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        q_gamma,
        k_gamma,
        kv_scales,
        qkv,
        xq,
        heads_out,
        residual_out,
        ffn_in,
        residual_in,
        gamma1,
        gamma2,
        layer_scalar,
        e,
        batch_size,
        num_layers,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
        scale,
        epsilon1,
        epsilon2,
        epsilon_in,
        data,
        tcm,
        signals,
        rows,
        workspace,
    )


@inline(.never)
def fused_attn_mxfp6_decode_allreduce_norm_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool = False,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
    with_allreduce: Bool = True,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[DType.float16, deferred_kv, dma_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads_out: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_in: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    epsilon1: Float32,
    epsilon2: Float32,
    data: MutPointer[UInt8, MutUnsafeAnyOrigin],
    tcm: MutPointer[UInt8, MutUnsafeAnyOrigin],
    signals: MutPointer[UInt32, MutUnsafeAnyOrigin],
):
    """`fused_attn_mxfp6_decode_allreduce_kernel`, then the post-attention
    norm chain on the reduced output: `residual_out = residual_in +
    rms_norm(output, gamma1)` and `ffn_in = rms_norm(residual_out, gamma2)`.

    The chain is otherwise its own single-core launch between the two
    collectives; the reduced output is already here.
    """
    fused_attn_mxfp6_decode_allreduce_kernel[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
        with_allreduce=with_allreduce,
    ](
        output,
        normed,
        qkv_w,
        o_w,
        freqs,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        q_gamma,
        k_gamma,
        kv_scales,
        qkv,
        xq,
        heads_out,
        e,
        batch_size,
        num_layers,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
        scale,
        data,
        tcm,
        signals,
    )
    # The decode kernel writes one token per sequence, so `output` has
    # exactly `batch_size` rows.
    rms_norm_fused_residual_scale_norm_kernel[num_cores=num_cores](
        ffn_in,
        residual_out,
        output,
        residual_in,
        gamma1,
        gamma2,
        layer_scalar,
        batch_size,
        e,
        epsilon1,
        epsilon2,
        Float16(0),
        Float16(0),
    )


@inline(.never)
def fused_qkv_rope_mxfp6_decode_kernel[
    num_cores: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    mx_block: Int,
    cache_is_int8: Bool = False,
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    store_k: Bool = True,
    store_v: Bool = True,
](
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    e: Int,
    q_dim: Int,
    combined: Int,
    head_dim: Int,
    n_kv_heads: Int,
    batch_size: Int,
    num_layers: Int,
    page_size: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
):
    """Fuses the decode QKV projection with RoPE and paged KV store."""
    gemv_mxfp6_kernel[num_cores, win_chunks](qkv, normed, qkv_w, e, combined)
    global_barrier[num_cores]()

    rope_norm_split_store_decode_kernel[
        num_cores=num_cores,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        store_k=store_k,
        store_v=store_v,
    ](
        xq,
        qkv,
        freqs,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        q_gamma,
        k_gamma,
        kv_scales,
        batch_size,
        batch_size,
        q_dim,
        combined,
        head_dim,
        n_kv_heads,
        num_layers,
        page_size,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
    )


@inline(.never)
def fused_norm_attn_mxfp6_decode_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool = False,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_output: Pointer[Float16, MutUnsafeAnyOrigin],
    input: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_input: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads_out: Pointer[Float16, MutUnsafeAnyOrigin],
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    epsilon1: Float32,
    epsilon2: Float32,
    qk_norm_eps: Float32,
    weight_offset1: Float16,
    weight_offset2: Float16,
    scale: Float16,
):
    """The whole block between the two collectives, in one launch.

    The layer-boundary norm pair (`rms_norm_fused_residual_scale_norm`: this
    layer's post-feedforward norm, the residual add, the layer scalar, and the
    next layer's input norm) followed by the attention block, so the five
    dispatches the graph emits between two collectives become one.

    The attention tail is a nested `@inline(.never)` call rather than inlined here:
    the composed chain is already five device functions deep, and the boundary
    is what keeps it under the JIT's inlining ceiling.
    """
    rms_norm_fused_residual_scale_norm_kernel[num_cores=num_cores](
        normed,
        residual_output,
        input,
        residual_input,
        gamma1,
        gamma2,
        layer_scalar,
        batch_size,
        e,
        epsilon1,
        epsilon2,
        weight_offset1,
        weight_offset2,
    )
    global_barrier[num_cores]()

    fused_attn_mxfp6_decode_kernel[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
    ](
        output,
        normed,
        qkv_w,
        o_w,
        freqs,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        q_gamma,
        k_gamma,
        kv_scales,
        qkv,
        xq,
        heads_out,
        e,
        batch_size,
        num_layers,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
        scale,
    )


# ===-----------------------------------------------------------------------===#
# Host wrapper
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _fused_decode_table_fits(batch_size: Int, max_pages_per_seq: Int) -> Bool:
    """Returns whether the fused launches' decode body holds the page table.

    The fused launches run that body at its own caps (`_FA_PAGED_DEC_*`).
    The DMA-KV ops' host check admits more, so their gates check these caps
    and send a launch past them to the separate stages.
    """
    return fa_paged_table_fits(
        batch_size,
        max_pages_per_seq,
        _FA_PAGED_DEC_MAX_BATCH,
        _FA_PAGED_DEC_MAX_LUT_PAGES_PER_SEQ,
    )


def _attn_mxfp6_decode_unfused[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[DType.float16, deferred_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    ctx: DeviceContext,
) raises:
    """Runs the attention block over caller-provided intermediates, without
    a collective.

    A single row uses the fused GEMV decode; other shapes use the GEMM +
    RoPE/store + attention + GEMM chain below. `attn_mxfp6_decode` sends
    single rows and multi-row tiles to the fused launches instead.

    `qkv`, `xq` and `heads` are the three intermediates, declared as op outputs
    so the graph owns them, which avoids a device malloc per layer. Every launch
    forms a strict read-after-write chain, ordered by the device queue.

    `deferred_kv` passes the cache as a `DeferredBuffer` the launch maps none
    of, so the pool is not bounded by what one launch can map (fp16 only).
    """
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime combined = q_dim + kv_dim if k_eq_v else q_dim + 2 * kv_dim

    # Single fused launch for decode.
    if total_seq_len == 1 and (
        not dma_kv or _fused_decode_table_fits(batch_size, max_pages_per_seq)
    ):
        comptime func = fused_attn_mxfp6_decode_kernel[
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            cache_is_int8=cache_is_int8,
            mx_block=mx_block,
            win_chunks=win_chunks,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ]
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            ctx.compile_function[func](),
            output,
            normed,
            qkv_w,
            o_w,
            freqs,
            row_offsets,
            cache_lengths,
            kv_blocks,
            lookup_table,
            q_gamma,
            k_gamma,
            kv_scales,
            qkv,
            xq,
            heads,
            e,
            batch_size,
            num_layers,
            max_pages_per_seq,
            layer_idx,
            qk_norm_eps,
            scale,
        )
        return

    matmul[num_cores=num_cores, tile_mode=1, b_transposed=True, b_mxfp6=True](
        qkv,
        normed,
        qkv_w.unsafe_bitcast[Float16](),
        Int32(total_seq_len),
        Int32(e),
        Int32(combined),
        ctx,
    )
    rope_norm_split_store_paged_ragged_npu[
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block if cache_is_int8 else 0,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ](
        qkv,
        freqs,
        xq,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        q_gamma,
        k_gamma,
        kv_scales,
        lookup_table,
        kv_scales,
        total_seq_len,
        batch_size,
        q_dim,
        combined,
        head_dim,
        n_kv_heads,
        num_layers,
        page_size,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
        ctx,
    )
    comptime _PREFILL_MASK = fa_ragged_paged_thread_mask[
        local_window=local_window,
        n_kv_heads=n_kv_heads,
        multicast_kv=False,
    ]()
    comptime if deferred_kv or dma_kv:
        comptime fa_kernel = flash_attention_ragged_paged_deferred[
            dtype=DType.float16,
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            max_batch=fa_paged_max_batch[dma_kv],
            max_lut_pages_per_seq=fa_paged_max_lut_pages_per_seq[dma_kv],
            local_window=local_window,
            dma_kv=dma_kv,
        ]
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=num_cores, core_thread_mask=UInt32(_PREFILL_MASK)
            ),
            ctx.compile_function[fa_kernel](),
            xq,
            kv_blocks,
            heads,
            row_offsets,
            cache_lengths,
            lookup_table,
            max_pages_per_seq,
            num_layers,
            UInt32(layer_idx),
            batch_size,
            scale,
            # A launch passes every declared argument; the deferred entry's
            # trailing default is passed dangling.
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
        )
    else:
        comptime fa_kernel = flash_attention_ragged_paged[
            dtype=DType.float16,
            num_cores=num_cores,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            kv_is_int8=cache_is_int8,
            mx_block=mx_block if cache_is_int8 else 0,
        ]
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=num_cores, core_thread_mask=UInt32(_PREFILL_MASK)
            ),
            ctx.compile_function[fa_kernel](),
            xq,
            kv_blocks,
            heads,
            row_offsets,
            cache_lengths,
            lookup_table,
            max_pages_per_seq,
            num_layers,
            UInt32(layer_idx),
            batch_size,
            scale,
            kv_scales,
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
            Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
        )
    matmul[num_cores=num_cores, tile_mode=1, b_transposed=True, b_mxfp6=True](
        output,
        heads,
        o_w.unsafe_bitcast[Float16](),
        Int32(total_seq_len),
        Int32(q_dim),
        Int32(e),
        ctx,
    )


@inline(.always)
def _tensor_desc[
    T: AnyType
](
    ctx: DeviceContext, p: Pointer[T, MutUnsafeAnyOrigin]
) raises -> QAicBufferDescriptor:
    # What the direct dispatch builds for a tensor argument: mapped from the
    # tensor's offset to the end of its backing buffer, remapped per command
    # buffer.
    var b = qaic_get_jit_buffer(ctx, p.unsafe_bitcast[NoneType]())
    return _ar_desc(b[0], b[1], b[2] - b[1], QAIC_DEV_BUF_RESIDENT_CMD_BUF)


def _attn_mxfp6_decode_fused[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    with_norm: Bool = False,
    with_pre_norm: Bool = False,
    # DMA-KV mode: the kernel takes the pool as a `DMAPointer` (see
    # `KVCacheArg`).
    dma_kv: Bool = False,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    rank: UInt32,
    n_ranks: UInt32,
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_in: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    epsilon1: Float32,
    epsilon2: Float32,
    pre_norm_input: Pointer[Float16, MutUnsafeAnyOrigin],
    pre_norm_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    epsilon_in: Float32,
    ctx: DeviceContext,
) raises:
    """One launch: the attention block and its allreduce, decode only. One
    rank runs it without the collective.

    Through the explicit-descriptor dispatch rather than `enqueue_function`,
    because the collective's symmetric regions are raw buffers outside the
    JIT buffer map and that path names them directly; one rank uses the
    same dispatch with placeholder regions, so both share one descriptor
    layout. The tensor descriptors reproduce what the direct dispatch would
    have built; the scalars ride inline. The runtime retains and resubmits
    this whole
    recording, so the fused launch is not re-recorded per token.
    """
    comptime kernel[
        with_allreduce: Bool
    ] = fused_attn_mxfp6_decode_allreduce_kernel[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
        dma_kv=dma_kv,
        with_allreduce=with_allreduce,
    ]
    comptime norm_kernel[
        with_allreduce: Bool
    ] = fused_attn_mxfp6_decode_allreduce_norm_kernel[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
        dma_kv=dma_kv,
        with_allreduce=with_allreduce,
    ]
    var out_desc = _tensor_desc(ctx, output)
    var regions = _ar_region_descs(
        ctx,
        rank,
        n_ranks,
        e * size_of[Float16](),
        QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        "fused_attn_ar_size",
        out_desc,
    )

    # Argument slots in kernel-signature order: 15 tensors, 7 scalars, then
    # the three symmetric regions; `with_norm` adds 6 tensors and 2 scalars
    # (21 and 9).
    comptime _NPTR = 15 + (6 if with_norm else 0)
    comptime _NSCALAR = 7 + (2 if with_norm else 0)
    comptime _NARGS = _NPTR + _NSCALAR + 3
    var ints: List[Int] = [
        e,
        batch_size,
        num_layers,
        max_pages_per_seq,
        layer_idx,
    ]
    var eps: List[Float32] = [qk_norm_eps, epsilon1, epsilon2]
    var sc: List[Float16] = [scale]
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    for i in range(5):
        scalars[_NPTR + i] = QAicJitScalarArg(
            UInt64(Int(ints.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )
    scalars[_NPTR + 5] = QAicJitScalarArg(
        UInt64(Int(eps.unsafe_ptr())), UInt32(size_of[Float32]())
    )
    scalars[_NPTR + 6] = QAicJitScalarArg(
        UInt64(Int(sc.unsafe_ptr())), UInt32(size_of[Float16]())
    )
    comptime if with_norm:
        for i in range(2):
            scalars[_NPTR + 7 + i] = QAicJitScalarArg(
                UInt64(Int(eps.unsafe_ptr().unsafe_offset(1 + i))),
                UInt32(size_of[Float32]()),
            )

    var one = List(length=_NARGS, fill=out_desc)
    one[0] = out_desc
    one[1] = _tensor_desc(ctx, normed)
    one[2] = _tensor_desc(ctx, qkv_w)
    one[3] = _tensor_desc(ctx, o_w)
    one[4] = _tensor_desc(ctx, freqs)
    one[5] = _tensor_desc(ctx, row_offsets)
    one[6] = _tensor_desc(ctx, cache_lengths)
    one[7] = _tensor_desc(ctx, kv_blocks)
    one[8] = _tensor_desc(ctx, lookup_table)
    one[9] = _tensor_desc(ctx, q_gamma)
    one[10] = _tensor_desc(ctx, k_gamma)
    one[11] = _tensor_desc(ctx, kv_scales)
    one[12] = _tensor_desc(ctx, qkv)
    one[13] = _tensor_desc(ctx, xq)
    one[14] = _tensor_desc(ctx, heads)
    comptime if with_norm:
        one[15] = _tensor_desc(ctx, residual_out)
        one[16] = _tensor_desc(ctx, ffn_in)
        one[17] = _tensor_desc(ctx, residual_in)
        one[18] = _tensor_desc(ctx, gamma1)
        one[19] = _tensor_desc(ctx, gamma2)
        one[20] = _tensor_desc(ctx, layer_scalar)
    for i in range(3):
        one[_NPTR + _NSCALAR + i] = regions[i]
    var descs = List(
        length=_NARGS * num_cores,
        fill_with=lambda (i: Int) {imm one} -> QAicBufferDescriptor: one[
            i % _NARGS
        ],
    )
    comptime if with_norm:
        comptime for ar in range(2):
            comptime with_allreduce = ar == 1
            if _ar_active(n_ranks) == with_allreduce:
                qaic_launch[norm_kernel[with_allreduce]](
                    ctx,
                    descs.unsafe_ptr(),
                    _NARGS,
                    num_cores,
                    UInt32(NPU_ALL_THREADS),
                    scalar_args=scalars,
                )
    else:
        comptime for ar in range(2):
            comptime with_allreduce = ar == 1
            if _ar_active(n_ranks) == with_allreduce:
                qaic_launch[kernel[with_allreduce]](
                    ctx,
                    descs.unsafe_ptr(),
                    _NARGS,
                    num_cores,
                    UInt32(NPU_ALL_THREADS),
                    scalar_args=scalars,
                )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = ints^
    _ = eps^
    _ = sc^


def _attn_mxfp6_batch_fused[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    with_norm: Bool = False,
    with_pre_norm: Bool = False,
    # DMA-KV mode: the kernel takes the pool as a `DMAPointer` (see
    # `KVCacheArg`).
    dma_kv: Bool = False,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    rank: UInt32,
    n_ranks: UInt32,
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_in: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    epsilon1: Float32,
    epsilon2: Float32,
    pre_norm_input: Pointer[Float16, MutUnsafeAnyOrigin],
    pre_norm_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    epsilon_in: Float32,
    ctx: DeviceContext,
) raises:
    """Enqueues the multi-row Crouton composition; one rank runs it without
    the collective."""
    _ar_require_ranks["attn_mxfp6_batch"](Int(n_ranks))
    comptime kernel[with_allreduce: Bool] = fused_attn_mxfp6_batch_kernel[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
        dma_kv=dma_kv,
        with_norm=with_norm,
        with_pre_norm=with_pre_norm,
        with_allreduce=with_allreduce,
    ]
    comptime q_dim = n_heads * head_dim
    comptime combined = q_dim + (1 if k_eq_v else 2) * n_kv_heads * head_dim
    var workspace = ctx.enqueue_create_buffer[.float16](
        BATCH_CROUTON_ROWS * (2 * max(e, q_dim) + max(e, combined))
    )
    var out_desc = _tensor_desc(ctx, output)
    var regions = _ar_region_descs(
        ctx,
        rank,
        n_ranks,
        min(total_seq_len * e, QSHMEM_ALLREDUCE_MAX_ELEMS) * size_of[Float16](),
        QAIC_DEV_BUF_RESIDENT_KEEP,
        "fused_attn_batch_ar_size",
        out_desc,
    )
    # Norm slots remain valid placeholders when with_norm is false. The
    # final two slots hold the row count and the padded activation workspace.
    comptime _NPTR = 23
    comptime _NSCALAR = 10
    comptime _NARGS = _NPTR + _NSCALAR + 5
    var ints: List[Int] = [
        e,
        batch_size,
        num_layers,
        max_pages_per_seq,
        layer_idx,
        total_seq_len,
    ]
    var eps: List[Float32] = [qk_norm_eps, epsilon1, epsilon2, epsilon_in]
    var sc: List[Float16] = [scale]
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    for i in range(5):
        scalars[_NPTR + i] = QAicJitScalarArg(
            UInt64(Int(ints.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )
    scalars[_NPTR + 5] = QAicJitScalarArg(
        UInt64(Int(eps.unsafe_ptr())), UInt32(size_of[Float32]())
    )
    scalars[_NPTR + 6] = QAicJitScalarArg(
        UInt64(Int(sc.unsafe_ptr())), UInt32(size_of[Float16]())
    )
    for i in range(2):
        scalars[_NPTR + 7 + i] = QAicJitScalarArg(
            UInt64(Int(eps.unsafe_ptr().unsafe_offset(1 + i))),
            UInt32(size_of[Float32]()),
        )
    scalars[_NPTR + 9] = QAicJitScalarArg(
        UInt64(Int(eps.unsafe_ptr().unsafe_offset(3))),
        UInt32(size_of[Float32]()),
    )
    scalars[_NPTR + _NSCALAR + 3] = QAicJitScalarArg(
        UInt64(Int(ints.unsafe_ptr().unsafe_offset(5))), UInt32(size_of[Int]())
    )
    var one = List(length=_NARGS, fill=out_desc)
    one[0] = out_desc
    one[1] = _tensor_desc(ctx, normed)
    one[2] = _tensor_desc(ctx, pre_norm_input)
    one[3] = _tensor_desc(ctx, pre_norm_gamma)
    one[4] = _tensor_desc(ctx, qkv_w)
    one[5] = _tensor_desc(ctx, o_w)
    one[6] = _tensor_desc(ctx, freqs)
    one[7] = _tensor_desc(ctx, row_offsets)
    one[8] = _tensor_desc(ctx, cache_lengths)
    one[9] = _tensor_desc(ctx, kv_blocks)
    one[10] = _tensor_desc(ctx, lookup_table)
    one[11] = _tensor_desc(ctx, q_gamma)
    one[12] = _tensor_desc(ctx, k_gamma)
    one[13] = _tensor_desc(ctx, kv_scales)
    one[14] = _tensor_desc(ctx, qkv)
    one[15] = _tensor_desc(ctx, xq)
    one[16] = _tensor_desc(ctx, heads)
    one[17] = _tensor_desc(ctx, residual_out)
    one[18] = _tensor_desc(ctx, ffn_in)
    one[19] = _tensor_desc(ctx, residual_in)
    one[20] = _tensor_desc(ctx, gamma1)
    one[21] = _tensor_desc(ctx, gamma2)
    one[22] = _tensor_desc(ctx, layer_scalar)
    for i in range(3):
        one[_NPTR + _NSCALAR + i] = regions[i]
    one[_NPTR + _NSCALAR + 4] = _tensor_desc(
        ctx, workspace.unsafe_ptr().as_unsafe_any_origin()
    )
    var descs = List(
        length=_NARGS * num_cores,
        fill_with=lambda (i: Int) {imm one} -> QAicBufferDescriptor: one[
            i % _NARGS
        ],
    )
    comptime for ar in range(2):
        comptime with_allreduce = ar == 1
        if _ar_active(n_ranks) == with_allreduce:
            qaic_launch[kernel[with_allreduce]](
                ctx,
                descs.unsafe_ptr(),
                _NARGS,
                num_cores,
                UInt32(NPU_ALL_THREADS),
                scalar_args=scalars,
            )
    _ = workspace^
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = ints^
    _ = eps^
    _ = sc^


def _attn_mxfp6_batch_fused_deferred[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    with_norm: Bool = False,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: DeferredBuffer[DType.float16],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    rank: UInt32,
    n_ranks: UInt32,
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_in: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    epsilon1: Float32,
    epsilon2: Float32,
    pre_norm_input: Pointer[Float16, MutUnsafeAnyOrigin],
    pre_norm_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    epsilon_in: Float32,
    ctx: DeviceContext,
) raises:
    """The `_attn_mxfp6_batch_fused` launch over a deferred-mapped cache: the
    typed dispatch carries the `DeferredBuffer`, which the explicit-descriptor
    launch cannot, and the three symmetric regions ride as per-core
    `QAIC_DEV_BUF_RESIDENT_CMD_BUF` descriptor lists. The pre-norm slots are
    placeholders, as on the pointer path: no caller pre-norms."""
    comptime assert (
        not cache_is_int8
    ), "_attn_mxfp6_batch_fused_deferred: fp16 KV only"
    _ar_require_ranks["attn_mxfp6_batch"](Int(n_ranks))
    comptime kernel = fused_attn_mxfp6_batch_kernel[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
        with_norm=with_norm,
        deferred_kv=True,
    ]
    comptime q_dim = n_heads * head_dim
    comptime combined = q_dim + (1 if k_eq_v else 2) * n_kv_heads * head_dim
    var workspace = ctx.enqueue_create_buffer[.float16](
        BATCH_CROUTON_ROWS * (2 * max(e, q_dim) + max(e, combined))
    )
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]
    var payload_elements = min(total_seq_len * e, QSHMEM_ALLREDUCE_MAX_ELEMS)
    _ar_sync_header_nbytes(
        ctx,
        data_buf,
        Pointer(to=set[].header_nbytes[index]),
        UInt32(payload_elements * size_of[Float16]()),
        already_drained=False,
        site="fused_attn_batch_ar_size",
        rank=index,
        drains=Pointer(to=set[].drains[index]),
    )
    # One descriptor per core, as the DESCRIPTORS launch kind reads.
    var data_descs = List(
        length=num_cores,
        fill=_ar_desc(
            data_buf,
            UInt64(0),
            _AR_DATA_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
    )
    var tcm_descs = List(
        length=num_cores,
        fill=_ar_desc(
            tcm_buf, UInt64(0), _AR_TCM_BUF_BYTES, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    var sig_descs = List(
        length=num_cores,
        fill=_ar_desc(
            signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    _enqueue_function_non_device_passable(
        ctx,
        ctx.compile_function[kernel](),
        output,
        normed,
        pre_norm_input,
        pre_norm_gamma,
        qkv_w,
        o_w,
        freqs,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        q_gamma,
        k_gamma,
        kv_scales,
        qkv,
        xq,
        heads,
        residual_out,
        ffn_in,
        residual_in,
        gamma1,
        gamma2,
        layer_scalar,
        e,
        batch_size,
        num_layers,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
        scale,
        epsilon1,
        epsilon2,
        epsilon_in,
        data_descs,
        tcm_descs,
        sig_descs,
        total_seq_len,
        workspace.unsafe_ptr().as_unsafe_any_origin(),
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    _ = workspace^
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = data_descs^
    _ = tcm_descs^
    _ = sig_descs^


def _attn_mxfp6_decode_fused_deferred[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    with_norm: Bool = False,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: DeferredBuffer[DType.float16],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    rank: UInt32,
    n_ranks: UInt32,
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_in: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    epsilon1: Float32,
    epsilon2: Float32,
    ctx: DeviceContext,
) raises:
    """The `_attn_mxfp6_decode_fused` launch over a deferred-mapped cache: the
    typed dispatch carries the `DeferredBuffer`, which the explicit-descriptor
    launch cannot, and the three symmetric regions ride as per-core
    `QAIC_DEV_BUF_RESIDENT_CMD_BUF` descriptor lists."""
    comptime assert (
        not cache_is_int8
    ), "_attn_mxfp6_decode_fused_deferred: fp16 KV only"
    if n_ranks <= 1:
        raise Error(
            "_attn_mxfp6_decode_fused_deferred: needs ranks, got ",
            Int(n_ranks),
        )
    comptime kernel = fused_attn_mxfp6_decode_allreduce_kernel[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
        deferred_kv=True,
    ]
    comptime norm_kernel = fused_attn_mxfp6_decode_allreduce_norm_kernel[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
        deferred_kv=True,
    ]
    var index = Int(rank)
    var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
    var data_buf = set[].data_bufs[index]
    var tcm_buf = set[].tcm_bufs[index]
    var signal_buf = set[].signal_bufs[index]
    _ar_sync_header_nbytes(
        ctx,
        data_buf,
        Pointer(to=set[].header_nbytes[index]),
        UInt32(e * size_of[Float16]()),
        already_drained=False,
        site="fused_attn_ar_size",
        rank=index,
        drains=Pointer(to=set[].drains[index]),
    )

    # One descriptor per core, as the DESCRIPTORS launch kind reads.
    var data_descs = List(
        length=num_cores,
        fill=_ar_desc(
            data_buf,
            UInt64(0),
            _AR_DATA_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        ),
    )
    var tcm_descs = List(
        length=num_cores,
        fill=_ar_desc(
            tcm_buf, UInt64(0), _AR_TCM_BUF_BYTES, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    var sig_descs = List(
        length=num_cores,
        fill=_ar_desc(
            signal_buf, UInt64(0), UInt64(4096), QAIC_DEV_BUF_RESIDENT_CMD_BUF
        ),
    )
    comptime if with_norm:
        _enqueue_function_non_device_passable(
            ctx,
            ctx.compile_function[norm_kernel](),
            output,
            normed,
            qkv_w,
            o_w,
            freqs,
            row_offsets,
            cache_lengths,
            kv_blocks,
            lookup_table,
            q_gamma,
            k_gamma,
            kv_scales,
            qkv,
            xq,
            heads,
            residual_out,
            ffn_in,
            residual_in,
            gamma1,
            gamma2,
            layer_scalar,
            e,
            batch_size,
            num_layers,
            max_pages_per_seq,
            layer_idx,
            qk_norm_eps,
            scale,
            epsilon1,
            epsilon2,
            data_descs,
            tcm_descs,
            sig_descs,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    else:
        _enqueue_function_non_device_passable(
            ctx,
            ctx.compile_function[kernel](),
            output,
            normed,
            qkv_w,
            o_w,
            freqs,
            row_offsets,
            cache_lengths,
            kv_blocks,
            lookup_table,
            q_gamma,
            k_gamma,
            kv_scales,
            qkv,
            xq,
            heads,
            e,
            batch_size,
            num_layers,
            max_pages_per_seq,
            layer_idx,
            qk_norm_eps,
            scale,
            data_descs,
            tcm_descs,
            sig_descs,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = data_descs^
    _ = tcm_descs^
    _ = sig_descs^


def attn_mxfp6_decode[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[DType.float16, deferred_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    ctx: DeviceContext,
    rank: UInt32 = 0,
    n_ranks: UInt32 = 0,
) raises:
    """Runs the attention block, allreducing the result when `n_ranks > 1`.

    Multi-row batches that fit one Crouton tile use one HMX/Crouton launch,
    and single decode rows the fused single-row launch, in pointer mode over
    the launch-mapped cache and in deferred mode over the `DeferredBuffer` the
    launch maps none of. Other shapes, a caller that runs the collective
    itself (`n_ranks == 0`), and one rank in deferred mode use separate
    stages.
    """
    _ar_require_ranks["attn_mxfp6_decode"](Int(n_ranks))
    # The deferred launches carry the collective regions, so a deferred
    # cache needs ranks for them; one rank runs separate stages there.
    comptime min_ranks: UInt32 = 2 if deferred_kv else 1
    # The fused kernel's workspace holds one fixed-height Crouton tile.
    if (
        n_ranks >= min_ranks
        and batch_size > 1
        and batch_size <= BATCH_CROUTON_ROWS
        and batch_size == total_seq_len
        and fa_paged_table_fits(batch_size, max_pages_per_seq)
        and e % 64 == 0
        and head_dim % 64 == 0
    ):
        comptime if deferred_kv:
            _attn_mxfp6_batch_fused_deferred[
                num_cores=num_cores,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                interleaved=interleaved,
                k_eq_v=k_eq_v,
                cache_is_int8=cache_is_int8,
                mx_block=mx_block,
                win_chunks=win_chunks,
            ](
                output,
                qkv,
                xq,
                heads,
                normed,
                qkv_w,
                o_w,
                freqs,
                row_offsets,
                cache_lengths,
                kv_blocks,
                lookup_table,
                q_gamma,
                k_gamma,
                kv_scales,
                total_seq_len,
                e,
                batch_size,
                num_layers,
                max_pages_per_seq,
                layer_idx,
                qk_norm_eps,
                scale,
                rank,
                n_ranks,
                output,
                output,
                output,
                output,
                output,
                output,
                Float32(0),
                Float32(0),
                normed,
                q_gamma,
                Float32(0),
                ctx,
            )
        else:
            _attn_mxfp6_batch_fused[
                num_cores=num_cores,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                interleaved=interleaved,
                k_eq_v=k_eq_v,
                cache_is_int8=cache_is_int8,
                mx_block=mx_block,
                win_chunks=win_chunks,
                dma_kv=dma_kv,
            ](
                output,
                qkv,
                xq,
                heads,
                normed,
                qkv_w,
                o_w,
                freqs,
                row_offsets,
                cache_lengths,
                kv_blocks,
                lookup_table,
                q_gamma,
                k_gamma,
                kv_scales,
                total_seq_len,
                e,
                batch_size,
                num_layers,
                max_pages_per_seq,
                layer_idx,
                qk_norm_eps,
                scale,
                rank,
                n_ranks,
                output,
                output,
                output,
                output,
                output,
                output,
                Float32(0),
                Float32(0),
                normed,
                q_gamma,
                Float32(0),
                ctx,
            )
        return
    if (
        n_ranks >= min_ranks
        and total_seq_len == 1
        and (
            not dma_kv
            or _fused_decode_table_fits(batch_size, max_pages_per_seq)
        )
    ):
        comptime if deferred_kv:
            _attn_mxfp6_decode_fused_deferred[
                num_cores=num_cores,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                interleaved=interleaved,
                k_eq_v=k_eq_v,
                cache_is_int8=cache_is_int8,
                mx_block=mx_block,
                win_chunks=win_chunks,
            ](
                output,
                qkv,
                xq,
                heads,
                normed,
                qkv_w,
                o_w,
                freqs,
                row_offsets,
                cache_lengths,
                kv_blocks,
                lookup_table,
                q_gamma,
                k_gamma,
                kv_scales,
                total_seq_len,
                e,
                batch_size,
                num_layers,
                max_pages_per_seq,
                layer_idx,
                qk_norm_eps,
                scale,
                rank,
                n_ranks,
                output,
                output,
                output,
                output,
                output,
                output,
                Float32(0),
                Float32(0),
                ctx,
            )
        else:
            _attn_mxfp6_decode_fused[
                num_cores=num_cores,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                interleaved=interleaved,
                k_eq_v=k_eq_v,
                cache_is_int8=cache_is_int8,
                mx_block=mx_block,
                win_chunks=win_chunks,
                dma_kv=dma_kv,
            ](
                output,
                qkv,
                xq,
                heads,
                normed,
                qkv_w,
                o_w,
                freqs,
                row_offsets,
                cache_lengths,
                kv_blocks,
                lookup_table,
                q_gamma,
                k_gamma,
                kv_scales,
                total_seq_len,
                e,
                batch_size,
                num_layers,
                max_pages_per_seq,
                layer_idx,
                qk_norm_eps,
                scale,
                rank,
                n_ranks,
                output,
                output,
                output,
                output,
                output,
                output,
                Float32(0),
                Float32(0),
                normed,
                q_gamma,
                Float32(0),
                ctx,
            )
        return
    _attn_mxfp6_decode_unfused[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ](
        output,
        qkv,
        xq,
        heads,
        normed,
        qkv_w,
        o_w,
        freqs,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        q_gamma,
        k_gamma,
        kv_scales,
        total_seq_len,
        e,
        batch_size,
        num_layers,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
        scale,
        ctx,
    )
    if n_ranks > 1:
        var out_p = output.unsafe_bitcast[NoneType]()
        if total_seq_len * e <= QSHMEM_ALLREDUCE_MAX_ELEMS:
            _allreduce_1stage_rank[.float16](
                out_p, out_p, total_seq_len * e, rank, n_ranks, ctx
            )
        else:
            _allreduce_2stage_rank[.float16](
                out_p, out_p, total_seq_len * e, rank, n_ranks, ctx
            )


# ===-----------------------------------------------------------------------===#
# MAX op registrations
# ===-----------------------------------------------------------------------===#
#
# Hand-emitted (via `ops.inplace_custom`) from the Gemma4 attention layer; not a
# graph-compiler fusion, so shapes come from the caller's explicit `out_types`.
# The operand order is `kv_cache.rope_split_store.ragged.paged.with_qk_norm` followed
# by the parts of `attention.mha.ragged.paged` it does not already carry, with the two
# packed projection weights in front; the Python `ops.inplace_custom` call MUST
# pass `values` in this exact order.
#
# The attention geometry travels as parameters because the packed weights are
# opaque byte grids with no `[out, in]` view to read it off.


def attn_mxfp6_decode_norm[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    mx_block: Int = mxint8_block[head_dim](),
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_in: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks: KVCacheArg[DType.float16, deferred_kv],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_in: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    total_seq_len: Int,
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    epsilon1: Float32,
    epsilon2: Float32,
    ctx: DeviceContext,
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    """Folds the norm chain into the attention launch for single decode rows
    and for multi-row inputs that fit one Crouton tile, allreducing first when
    `n_ranks > 1`.

    Other shapes, a caller that runs the collective itself (`n_ranks == 0`),
    and one rank in deferred mode run the norm chain after the separate
    projection/attention launches and collective. The Crouton batch launch
    runs in deferred mode too, over the `DeferredBuffer` the launch maps
    none of (see `attn_mxfp6_decode`).
    """
    _ar_require_ranks["attn_mxfp6_decode_norm"](Int(n_ranks))
    # The deferred launches carry the collective regions, so a deferred
    # cache needs ranks for them; one rank runs separate stages there.
    comptime min_ranks: UInt32 = 2 if deferred_kv else 1
    # The fused kernel's workspace holds one fixed-height Crouton tile.
    if (
        n_ranks >= min_ranks
        and batch_size > 1
        and batch_size <= BATCH_CROUTON_ROWS
        and batch_size == total_seq_len
        and fa_paged_table_fits(batch_size, max_pages_per_seq)
        and e % 64 == 0
        and head_dim % 64 == 0
    ):
        comptime if deferred_kv:
            _attn_mxfp6_batch_fused_deferred[
                num_cores=num_cores,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                interleaved=interleaved,
                k_eq_v=k_eq_v,
                cache_is_int8=cache_is_int8,
                mx_block=mx_block,
                win_chunks=win_chunks,
                with_norm=True,
            ](
                output,
                qkv,
                xq,
                heads,
                normed,
                qkv_w,
                o_w,
                freqs,
                row_offsets,
                cache_lengths,
                kv_blocks,
                lookup_table,
                q_gamma,
                k_gamma,
                kv_scales,
                total_seq_len,
                e,
                batch_size,
                num_layers,
                max_pages_per_seq,
                layer_idx,
                qk_norm_eps,
                scale,
                rank,
                n_ranks,
                residual_out,
                ffn_in,
                residual_in,
                gamma1,
                gamma2,
                layer_scalar,
                epsilon1,
                epsilon2,
                normed,
                q_gamma,
                Float32(0),
                ctx,
            )
        else:
            _attn_mxfp6_batch_fused[
                num_cores=num_cores,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                interleaved=interleaved,
                k_eq_v=k_eq_v,
                cache_is_int8=cache_is_int8,
                mx_block=mx_block,
                win_chunks=win_chunks,
                with_norm=True,
                dma_kv=dma_kv,
            ](
                output,
                qkv,
                xq,
                heads,
                normed,
                qkv_w,
                o_w,
                freqs,
                row_offsets,
                cache_lengths,
                kv_blocks,
                lookup_table,
                q_gamma,
                k_gamma,
                kv_scales,
                total_seq_len,
                e,
                batch_size,
                num_layers,
                max_pages_per_seq,
                layer_idx,
                qk_norm_eps,
                scale,
                rank,
                n_ranks,
                residual_out,
                ffn_in,
                residual_in,
                gamma1,
                gamma2,
                layer_scalar,
                epsilon1,
                epsilon2,
                normed,
                q_gamma,
                Float32(0),
                ctx,
            )
        return
    if (
        n_ranks >= min_ranks
        and total_seq_len == 1
        and (
            not dma_kv
            or _fused_decode_table_fits(batch_size, max_pages_per_seq)
        )
    ):
        comptime if deferred_kv:
            _attn_mxfp6_decode_fused_deferred[
                num_cores=num_cores,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                interleaved=interleaved,
                k_eq_v=k_eq_v,
                cache_is_int8=cache_is_int8,
                mx_block=mx_block,
                win_chunks=win_chunks,
                with_norm=True,
            ](
                output,
                qkv,
                xq,
                heads,
                normed,
                qkv_w,
                o_w,
                freqs,
                row_offsets,
                cache_lengths,
                kv_blocks,
                lookup_table,
                q_gamma,
                k_gamma,
                kv_scales,
                total_seq_len,
                e,
                batch_size,
                num_layers,
                max_pages_per_seq,
                layer_idx,
                qk_norm_eps,
                scale,
                rank,
                n_ranks,
                residual_out,
                ffn_in,
                residual_in,
                gamma1,
                gamma2,
                layer_scalar,
                epsilon1,
                epsilon2,
                ctx,
            )
        else:
            _attn_mxfp6_decode_fused[
                num_cores=num_cores,
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                interleaved=interleaved,
                k_eq_v=k_eq_v,
                cache_is_int8=cache_is_int8,
                mx_block=mx_block,
                win_chunks=win_chunks,
                with_norm=True,
                dma_kv=dma_kv,
            ](
                output,
                qkv,
                xq,
                heads,
                normed,
                qkv_w,
                o_w,
                freqs,
                row_offsets,
                cache_lengths,
                kv_blocks,
                lookup_table,
                q_gamma,
                k_gamma,
                kv_scales,
                total_seq_len,
                e,
                batch_size,
                num_layers,
                max_pages_per_seq,
                layer_idx,
                qk_norm_eps,
                scale,
                rank,
                n_ranks,
                residual_out,
                ffn_in,
                residual_in,
                gamma1,
                gamma2,
                layer_scalar,
                epsilon1,
                epsilon2,
                normed,
                q_gamma,
                Float32(0),
                ctx,
            )
        return
    attn_mxfp6_decode[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        mx_block=mx_block,
        win_chunks=win_chunks,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ](
        output,
        qkv,
        xq,
        heads,
        normed,
        qkv_w,
        o_w,
        freqs,
        row_offsets,
        cache_lengths,
        kv_blocks,
        lookup_table,
        q_gamma,
        k_gamma,
        kv_scales,
        total_seq_len,
        e,
        batch_size,
        num_layers,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
        scale,
        ctx,
        rank,
        n_ranks,
    )
    rms_norm_fused_residual_scale_norm[num_cores=num_cores](
        ffn_in,
        residual_out,
        output,
        residual_in,
        gamma1,
        gamma2,
        layer_scalar,
        total_seq_len,
        e,
        epsilon1,
        epsilon2,
        Float16(0),
        Float16(0),
        ctx,
    )


@inline(.always)
def _check_attn_operands[
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    k_eq_v: Bool,
](
    op: StaticString,
    e: Int,
    kv_page_size: Int,
    kv_heads: Int,
    kv_head_dim: Int,
    qkv_w_bytes: Int,
    o_w_bytes: Int,
) raises:
    """Raises unless the declared geometry matches the cache and the grids."""
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime combined = q_dim + kv_dim if k_eq_v else q_dim + 2 * kv_dim
    if (
        kv_page_size != page_size
        or kv_heads != n_kv_heads
        or kv_head_dim != head_dim
    ):
        raise Error(
            op,
            (
                ": kv_blocks geometry does not match the declared parameters;"
                " expected page_size/n_kv_heads/head_dim "
            ),
            page_size,
            "/",
            n_kv_heads,
            "/",
            head_dim,
        )
    if qkv_w_bytes != _grid_bytes(combined, e):
        raise Error(
            op,
            (
                ": qkv weight byte count does not match the checkpoint MXFP6"
                " grid for the declared head geometry"
            ),
        )
    if o_w_bytes != _grid_bytes(e, q_dim):
        raise Error(
            op,
            (
                ": output-projection weight byte count does not match the"
                " checkpoint MXFP6 grid for the declared head geometry"
            ),
        )


@extensibility.register("attention.attn_mxfp6_decode", DRAGONFLY)
struct AttnMxfp6Decode:
    """Gemma4's MXFP6 attention block, fp16 KV cache, as one launch.

    Replaces the qkv projection, the norm + RoPE + paged KV store, the paged
    attention and the output projection -- four dispatches -- with one on the
    decode path. `total_seq_len > 1` falls back to those same four kernels.
    `deferred_kv` passes the cache as a `DeferredBuffer` the launch maps
    none of, so the pool is not bounded by what one launch can map.
    """

    @staticmethod
    def execute[
        n_heads: Int,
        head_dim: Int,
        n_kv_heads: Int,
        page_size: Int,
        interleaved: Bool,
        eps_recip: Int,
        k_eq_v: Bool,
        local_window_size: Int = -1,
        rank_id: Int = 0,
        num_ranks: Int = 0,
        deferred_kv: Bool = False,
        dma_kv: Bool = False,
    ](
        output: Some[Output & Tensor],
        # The three intermediates, declared as outputs so the graph owns them.
        # The op-by-op chain materializes exactly these, so this is not new
        # memory; see `attn_mxfp6_decode` for why they are not allocated here.
        qkv_out: Some[Output & Tensor],
        xq_out: Some[Output & Tensor],
        heads_out: Some[Output & Tensor],
        normed: Some[Input & Tensor],
        qkv_w: Some[Input & Tensor],
        o_w: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv_out), TileTensorable)
        comptime assert conforms_to(type_of(xq_out), TileTensorable)
        comptime assert conforms_to(type_of(heads_out), TileTensorable)
        comptime assert conforms_to(type_of(normed), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w), TileTensorable)
        comptime assert conforms_to(type_of(o_w), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv_out).rank == 2
        comptime assert type_of(xq_out).rank == 2
        comptime assert type_of(heads_out).rank == 2
        comptime assert type_of(normed).rank == 2
        comptime assert type_of(qkv_w).rank == 2
        comptime assert type_of(o_w).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "attn_mxfp6_decode: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime local_window = (
            local_window_size if local_window_size > 0 else 0
        )
        var e = Int(Int(normed.shape()[1].value()))
        _check_attn_operands[
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            k_eq_v=k_eq_v,
        ](
            "attn_mxfp6_decode",
            e,
            Int(Int(kv_blocks.shape()[3].value())),
            Int(Int(kv_blocks.shape()[4].value())),
            Int(Int(kv_blocks.shape()[5].value())),
            Int(Int(qkv_w.shape()[0].value()))
            * Int(Int(qkv_w.shape()[1].value()))
            * 2,
            Int(Int(o_w.shape()[0].value()))
            * Int(Int(o_w.shape()[1].value()))
            * 2,
        )
        check_fa_paged_table(
            "attn_mxfp6_decode",
            Int(Int(input_row_offsets.shape()[0].value())) - 1,
            Int(Int(kv_lookup_table.shape()[1].value())),
            fa_paged_max_batch[dma_kv],
            fa_paged_max_lut_pages_per_seq[dma_kv],
        )
        comptime if deferred_kv or dma_kv:
            comptime assert type_of(kv_blocks).dtype == DType.float16, (
                "attn_mxfp6_decode with deferred_kv or dma_kv: fp16 KV"
                " only (int8 KV -> the .mxint8 op)"
            )
        var lut_ptr = (
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        # The cache argument: the pool's pointer, or in deferred mode the
        # `DeferredBuffer` covering it, unmapped by the launch.
        var blocks_ptr = (
            kv_blocks.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
        )
        var blocks_arg: KVCacheArg[DType.float16, deferred_kv]
        comptime if deferred_kv:
            blocks_arg = deferred_kv_blocks(
                kv_blocks.to_tile_tensor[DType.float16]()
            )
        else:
            blocks_arg = blocks_ptr
        # No scale operand on the fp16 path, and a dangling pointer faults
        # the JIT buffer map, so a live buffer stands in as a never-read
        # operand (the idiom the fp16 attention dispatch already uses): the
        # cache in pointer mode, the lookup table in deferred and DMA-KV mode,
        # where the cache must not be mapped as a plain pointer.
        var scales_stand_in = lut_ptr.unsafe_bitcast[
            Float16
        ]().as_unsafe_any_origin() if (deferred_kv or dma_kv) else blocks_ptr
        attn_mxfp6_decode[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            cache_is_int8=False,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ](
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            qkv_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            xq_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            heads_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            normed.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            qkv_w.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]](),
            o_w.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]](),
            freqs_cis.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            blocks_arg,
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            q_gamma.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_gamma.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            scales_stand_in,
            Int(Int(normed.shape()[0].value())),
            e,
            Int(Int(input_row_offsets.shape()[0].value())) - 1,
            Int(Int(kv_blocks.shape()[2].value())),
            Int(Int(kv_lookup_table.shape()[1].value())),
            Int(layer_idx),
            Float32(1) / Float32(eps_recip),
            scale.cast[.float16](),
            ctx,
            UInt32(rank_id),
            UInt32(num_ranks),
        )


@extensibility.register("attention.attn_mxfp6_decode.mxint8", DRAGONFLY)
struct AttnMxfp6DecodeMxint8:
    """`attention.attn_mxfp6_decode` over a per-block MXINT8 int8 KV cache.

    Same operands plus the paged fp16 `kv_scales` buffer the int8 store writes
    and the int8 attention reads, inserted after `kv_lookup_table` -- matching
    where `...with_qk_norm.scaled` and `attention.mha.ragged.paged.scaled` put it.
    """

    @staticmethod
    def execute[
        n_heads: Int,
        head_dim: Int,
        n_kv_heads: Int,
        page_size: Int,
        interleaved: Bool,
        eps_recip: Int,
        k_eq_v: Bool,
        local_window_size: Int = -1,
        rank_id: Int = 0,
        num_ranks: Int = 0,
    ](
        output: Some[Output & Tensor],
        # The three intermediates, declared as outputs so the graph owns them.
        # The op-by-op chain materializes exactly these, so this is not new
        # memory; see `attn_mxfp6_decode` for why they are not allocated here.
        qkv_out: Some[Output & Tensor],
        xq_out: Some[Output & Tensor],
        heads_out: Some[Output & Tensor],
        normed: Some[Input & Tensor],
        qkv_w: Some[Input & Tensor],
        o_w: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        kv_scales: Some[MutableInput & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv_out), TileTensorable)
        comptime assert conforms_to(type_of(xq_out), TileTensorable)
        comptime assert conforms_to(type_of(heads_out), TileTensorable)
        comptime assert conforms_to(type_of(normed), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w), TileTensorable)
        comptime assert conforms_to(type_of(o_w), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv_out).rank == 2
        comptime assert type_of(xq_out).rank == 2
        comptime assert type_of(heads_out).rank == 2
        comptime assert type_of(normed).rank == 2
        comptime assert type_of(qkv_w).rank == 2
        comptime assert type_of(o_w).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_scales).rank == 6
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "attn_mxfp6_decode.mxint8: unsupported target ",
                ctx.target.device_kind_label(),
            )
        # The frozen per-head / per-channel int8 variants quantize differently
        # from the per-block store this composes. Refusing is the point: a fused
        # op must never silently take a different quantization from the chain it
        # replaces, so flipping either selector must break the build, not the
        # numerics.
        comptime assert not _INT8_KV_PERHEAD and not _INT8_KV_PERCHAN, (
            "attn_mxfp6_decode.mxint8 composes the per-block MXINT8 store and"
            " read only; the frozen per-head / per-channel int8 variants are"
            " not covered"
        )
        comptime local_window = (
            local_window_size if local_window_size > 0 else 0
        )
        var e = Int(Int(normed.shape()[1].value()))
        _check_attn_operands[
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            k_eq_v=k_eq_v,
        ](
            "attn_mxfp6_decode.mxint8",
            e,
            Int(Int(kv_blocks.shape()[3].value())),
            Int(Int(kv_blocks.shape()[4].value())),
            Int(Int(kv_blocks.shape()[5].value())),
            Int(Int(qkv_w.shape()[0].value()))
            * Int(Int(qkv_w.shape()[1].value()))
            * 2,
            Int(Int(o_w.shape()[0].value()))
            * Int(Int(o_w.shape()[1].value()))
            * 2,
        )
        check_fa_paged_table(
            "attn_mxfp6_decode.mxint8",
            Int(Int(input_row_offsets.shape()[0].value())) - 1,
            Int(Int(kv_lookup_table.shape()[1].value())),
        )
        attn_mxfp6_decode[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            cache_is_int8=True,
        ](
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            qkv_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            xq_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            heads_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            normed.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            qkv_w.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]](),
            o_w.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]](),
            freqs_cis.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            # The int8 cache travels as an fp16 reinterpret, which is what both
            # the store and the read kernels take; they re-bitcast internally.
            kv_blocks.to_tile_tensor[DType.int8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[.float16]](),
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            q_gamma.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_gamma.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            kv_scales.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            Int(Int(normed.shape()[0].value())),
            e,
            Int(Int(input_row_offsets.shape()[0].value())) - 1,
            Int(Int(kv_blocks.shape()[2].value())),
            Int(Int(kv_lookup_table.shape()[1].value())),
            Int(layer_idx),
            Float32(1) / Float32(eps_recip),
            scale.cast[.float16](),
            ctx,
            UInt32(rank_id),
            UInt32(num_ranks),
        )


@extensibility.register("attention.attn_mxfp6_decode_norm", DRAGONFLY)
struct AttnMxfp6DecodeNorm:
    """`attention.attn_mxfp6_decode` plus the post-attention norm chain
    (`post_attention_layernorm`, the residual add, `pre_feedforward_layernorm`),
    fp16 KV cache. Outputs the new residual stream and the normed FFN input;
    on the fused decode path the chain rides the attention launch.
    `deferred_kv` passes the cache as a `DeferredBuffer` the launch maps
    none of, so the pool is not bounded by what one launch can map.
    """

    @staticmethod
    def execute[
        n_heads: Int,
        head_dim: Int,
        n_kv_heads: Int,
        page_size: Int,
        interleaved: Bool,
        eps_recip: Int,
        k_eq_v: Bool,
        eps1_recip: Int,
        eps2_recip: Int,
        local_window_size: Int = -1,
        rank_id: Int = 0,
        num_ranks: Int = 0,
        deferred_kv: Bool = False,
        dma_kv: Bool = False,
    ](
        residual_out: Some[Output & Tensor],
        ffn_in: Some[Output & Tensor],
        output: Some[Output & Tensor],
        qkv_out: Some[Output & Tensor],
        xq_out: Some[Output & Tensor],
        heads_out: Some[Output & Tensor],
        normed: Some[Input & Tensor],
        qkv_w: Some[Input & Tensor],
        o_w: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        residual_in: Some[Input & Tensor],
        gamma1: Some[Input & Tensor],
        gamma2: Some[Input & Tensor],
        layer_scalar: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(residual_out), TileTensorable)
        comptime assert conforms_to(type_of(ffn_in), TileTensorable)
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv_out), TileTensorable)
        comptime assert conforms_to(type_of(xq_out), TileTensorable)
        comptime assert conforms_to(type_of(heads_out), TileTensorable)
        comptime assert conforms_to(type_of(normed), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w), TileTensorable)
        comptime assert conforms_to(type_of(o_w), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(residual_in), TileTensorable)
        comptime assert conforms_to(type_of(gamma1), TileTensorable)
        comptime assert conforms_to(type_of(gamma2), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar), TileTensorable)
        comptime assert type_of(residual_out).rank == 2
        comptime assert type_of(ffn_in).rank == 2
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv_out).rank == 2
        comptime assert type_of(xq_out).rank == 2
        comptime assert type_of(heads_out).rank == 2
        comptime assert type_of(normed).rank == 2
        comptime assert type_of(qkv_w).rank == 2
        comptime assert type_of(o_w).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(residual_in).rank == 2
        comptime assert type_of(gamma1).rank == 1
        comptime assert type_of(gamma2).rank == 1
        comptime assert type_of(layer_scalar).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "attn_mxfp6_decode_norm: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime local_window = max(local_window_size, 0)
        var e = Int(Int(normed.shape()[1].value()))
        _check_attn_operands[
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            k_eq_v=k_eq_v,
        ](
            "attn_mxfp6_decode_norm",
            e,
            Int(Int(kv_blocks.shape()[3].value())),
            Int(Int(kv_blocks.shape()[4].value())),
            Int(Int(kv_blocks.shape()[5].value())),
            Int(Int(qkv_w.shape()[0].value()))
            * Int(Int(qkv_w.shape()[1].value()))
            * 2,
            Int(Int(o_w.shape()[0].value()))
            * Int(Int(o_w.shape()[1].value()))
            * 2,
        )

        check_fa_paged_table(
            "attn_mxfp6_decode_norm",
            Int(Int(input_row_offsets.shape()[0].value())) - 1,
            Int(Int(kv_lookup_table.shape()[1].value())),
            fa_paged_max_batch[dma_kv],
            fa_paged_max_lut_pages_per_seq[dma_kv],
        )
        comptime if deferred_kv or dma_kv:
            comptime assert type_of(kv_blocks).dtype == DType.float16, (
                "attn_mxfp6_decode_norm with deferred_kv or dma_kv: fp16 KV"
                " only (int8 KV -> the .mxint8 op)"
            )
        var lut_ptr = (
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var blocks_ptr = (
            kv_blocks.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
        )
        var blocks_arg: KVCacheArg[DType.float16, deferred_kv]
        comptime if deferred_kv:
            blocks_arg = deferred_kv_blocks(
                kv_blocks.to_tile_tensor[DType.float16]()
            )
        else:
            blocks_arg = blocks_ptr
        # The never-read scale stand-in, as `attn_mxfp6_decode`'s.
        var scales_stand_in = lut_ptr.unsafe_bitcast[
            Float16
        ]().as_unsafe_any_origin() if (deferred_kv or dma_kv) else blocks_ptr
        attn_mxfp6_decode_norm[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            cache_is_int8=False,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ](
            residual_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            ffn_in.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            qkv_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            xq_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            heads_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            normed.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            qkv_w.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]](),
            o_w.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]](),
            freqs_cis.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            blocks_arg,
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            q_gamma.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_gamma.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            scales_stand_in,
            residual_in.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma1.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma2.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            layer_scalar.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            Int(Int(normed.shape()[0].value())),
            e,
            Int(Int(input_row_offsets.shape()[0].value())) - 1,
            Int(Int(kv_blocks.shape()[2].value())),
            Int(Int(kv_lookup_table.shape()[1].value())),
            Int(layer_idx),
            Float32(1) / Float32(eps_recip),
            scale.cast[.float16](),
            Float32(1) / Float32(eps1_recip),
            Float32(1) / Float32(eps2_recip),
            ctx,
            UInt32(rank_id),
            UInt32(num_ranks),
        )


@extensibility.register("attention.attn_mxfp6_decode_norm.mxint8", DRAGONFLY)
struct AttnMxfp6DecodeNormMxint8:
    """`attention.attn_mxfp6_decode` plus the post-attention norm chain
    (`post_attention_layernorm`, the residual add, `pre_feedforward_layernorm`),
    per-block MXINT8 int8 KV cache. Outputs the new residual stream and the normed FFN input;
    on the fused decode path the chain rides the attention launch."""

    @staticmethod
    def execute[
        n_heads: Int,
        head_dim: Int,
        n_kv_heads: Int,
        page_size: Int,
        interleaved: Bool,
        eps_recip: Int,
        k_eq_v: Bool,
        eps1_recip: Int,
        eps2_recip: Int,
        local_window_size: Int = -1,
        rank_id: Int = 0,
        num_ranks: Int = 0,
    ](
        residual_out: Some[Output & Tensor],
        ffn_in: Some[Output & Tensor],
        output: Some[Output & Tensor],
        qkv_out: Some[Output & Tensor],
        xq_out: Some[Output & Tensor],
        heads_out: Some[Output & Tensor],
        normed: Some[Input & Tensor],
        qkv_w: Some[Input & Tensor],
        o_w: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        freqs_cis: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        kv_scales: Some[MutableInput & Tensor],
        residual_in: Some[Input & Tensor],
        gamma1: Some[Input & Tensor],
        gamma2: Some[Input & Tensor],
        layer_scalar: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(residual_out), TileTensorable)
        comptime assert conforms_to(type_of(ffn_in), TileTensorable)
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(qkv_out), TileTensorable)
        comptime assert conforms_to(type_of(xq_out), TileTensorable)
        comptime assert conforms_to(type_of(heads_out), TileTensorable)
        comptime assert conforms_to(type_of(normed), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w), TileTensorable)
        comptime assert conforms_to(type_of(o_w), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales), TileTensorable)
        comptime assert conforms_to(type_of(residual_in), TileTensorable)
        comptime assert conforms_to(type_of(gamma1), TileTensorable)
        comptime assert conforms_to(type_of(gamma2), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar), TileTensorable)
        comptime assert type_of(residual_out).rank == 2
        comptime assert type_of(ffn_in).rank == 2
        comptime assert type_of(output).rank == 2
        comptime assert type_of(qkv_out).rank == 2
        comptime assert type_of(xq_out).rank == 2
        comptime assert type_of(heads_out).rank == 2
        comptime assert type_of(normed).rank == 2
        comptime assert type_of(qkv_w).rank == 2
        comptime assert type_of(o_w).rank == 2
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(residual_in).rank == 2
        comptime assert type_of(gamma1).rank == 1
        comptime assert type_of(gamma2).rank == 1
        comptime assert type_of(layer_scalar).rank == 1
        comptime assert type_of(kv_scales).rank == 6
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "attn_mxfp6_decode_norm: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime local_window = max(local_window_size, 0)
        var e = Int(Int(normed.shape()[1].value()))
        _check_attn_operands[
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            k_eq_v=k_eq_v,
        ](
            "attn_mxfp6_decode_norm",
            e,
            Int(Int(kv_blocks.shape()[3].value())),
            Int(Int(kv_blocks.shape()[4].value())),
            Int(Int(kv_blocks.shape()[5].value())),
            Int(Int(qkv_w.shape()[0].value()))
            * Int(Int(qkv_w.shape()[1].value()))
            * 2,
            Int(Int(o_w.shape()[0].value()))
            * Int(Int(o_w.shape()[1].value()))
            * 2,
        )

        check_fa_paged_table(
            "attn_mxfp6_decode_norm.mxint8",
            Int(Int(input_row_offsets.shape()[0].value())) - 1,
            Int(Int(kv_lookup_table.shape()[1].value())),
        )
        attn_mxfp6_decode_norm[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            cache_is_int8=True,
        ](
            residual_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            ffn_in.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            output.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            qkv_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            xq_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            heads_out.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            normed.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            qkv_w.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]](),
            o_w.to_tile_tensor[DType.uint16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.uint8]](),
            freqs_cis.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            kv_blocks.to_tile_tensor[DType.int8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[.float16]](),
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            q_gamma.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_gamma.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            kv_scales.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            residual_in.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma1.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma2.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            layer_scalar.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            Int(Int(normed.shape()[0].value())),
            e,
            Int(Int(input_row_offsets.shape()[0].value())) - 1,
            Int(Int(kv_blocks.shape()[2].value())),
            Int(Int(kv_lookup_table.shape()[1].value())),
            Int(layer_idx),
            Float32(1) / Float32(eps_recip),
            scale.cast[.float16](),
            Float32(1) / Float32(eps1_recip),
            Float32(1) / Float32(eps2_recip),
            ctx,
            UInt32(rank_id),
            UInt32(num_ranks),
        )
