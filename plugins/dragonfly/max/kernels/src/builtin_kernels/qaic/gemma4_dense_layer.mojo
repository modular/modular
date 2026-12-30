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
"""The decode body of a dense Gemma4 layer with QSHMEM hidden by prefetch.

Core 0 runs each collective while the middle cores issue the first weight
window of the next projection. The following norm preserves that window in
the top of VTCM, and the projection consumes its DMA handle. A layer group can
carry the returned QKV handle directly into the next layer's attention body.

Limits: `dense.gemma4_dense_layer` takes one decode row and
`dense.gemma4_dense_layer_group` one or more rows, one per sequence, in groups
of three layers. Both need an fp16 KV cache, a batch and lookup tables within
the caps of the KV mode (`fa_paged_max_batch`), MXFP6 weights and a hidden
size whose early weight window fits in VTCM; several rows also need at least
two ranks and `hidden` and `head_dim` multiples of 64. The host checks raise
outside these limits.
"""

from max.gpu.host import DeviceContext, Dim

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from layout import TileTensor

from qaic_max.host.qaic import (
    _enqueue_function_non_device_passable,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicBufferDescriptor,
    QAicJitScalarArg,
)
from qaic_max.mapping import DeferredBuffer
from qaic_max.target import NPU_ALL_THREADS, npu_core_idx, npu_thread_idx
from qaic_max.qshim import INVALID_UDMA_HANDLE
from std.sys import size_of
from std.utils import StaticTuple

from ._device import DRAGONFLY
from .ffn_mega_moe.gemma4_moe_layer import _enqueue_layer_kernel, _kv_ptr_slot
from .fused_attn_mxfp6 import (
    _check_attn_operands,
    _tensor_desc,
    fused_attn_mxfp6_batch_kernel,
    fused_attn_mxfp6_decode_body,
)
from .fused_gemv_allreduce import (
    _check_mxfp6_ffn_weights,
    ffn_mxfp6_batch_allreduce_kernel,
)
from .gemv_mxfp6 import (
    MXFP6_GEMV_WIN_CHUNKS,
    gemv_mxfp6_early_kernel,
    gemv_mxfp6_early_reserve_bytes,
    gemv_mxfp6_early_round_fits,
    gemv_mxfp6_issue_first,
    gemv_mxfp6_kernel,
)
from .kv_cache.deferred import KVCacheArg, deferred_kv_blocks
from .qshmem_allreduce import (
    QSHMEM_ALLREDUCE_MAX_ELEMS,
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _ar_require_ranks,
    _ar_sync_header_nbytes,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_put_body,
)
from .rms_norm import (
    rms_norm_fused_residual_add_kernel,
    rms_norm_fused_residual_scale_norm_kernel,
    rms_norm_impl,
)
from .attention._mha_per_tile import (
    check_fa_paged_table,
    fa_paged_max_batch,
    fa_paged_max_lut_pages_per_seq,
)
from .tile.batch_crouton import batch_crouton_grid_rows
from .utils import DRAGONFLY_NUM_CORES, global_barrier

comptime _DENSE_NPTR = 30
comptime _DENSE_NSCALAR = 14
comptime _DENSE_NARGS = _DENSE_NPTR + _DENSE_NSCALAR + 3
comptime _DENSE_LAYER_GROUP = 3
comptime _DENSE_GROUP_SHARED_PTRS = StaticTuple[Int, 13](
    0, 1, 5, 12, 13, 14, 15, 16, 17, 18, 19, 28, 29
)
comptime _DENSE_GROUP_KIND_PTRS = StaticTuple[Int, 5](4, 6, 7, 8, 11)
comptime _DENSE_GROUP_LAYER_PTRS = StaticTuple[Int, 11](
    2, 3, 9, 10, 20, 21, 22, 23, 24, 25, 26
)
comptime _DENSE_GROUP_NPTR = 13 + 2 * 5 + _DENSE_LAYER_GROUP * 11 + 1
comptime _DENSE_GROUP_NSCALAR = 18
comptime _DENSE_GROUP_NARGS = (_DENSE_GROUP_NPTR + _DENSE_GROUP_NSCALAR + 3)


@inline(.always)
def gemma4_dense_layer_body[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    pre_norm: Bool,
    last: Bool,
    entry_round: Bool = False,
    early_qkv: Bool = False,
    next_qkv_n: Int = 0,
    win_chunks: Int = MXFP6_GEMV_WIN_CHUNKS,
    gelu_scale: Float64 = 1.0,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    attn_out: Pointer[Float16, MutUnsafeAnyOrigin],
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
    heads: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_out: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_up: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_after_attn: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_in: Pointer[Float16, MutUnsafeAnyOrigin],
    w_gate_up: Pointer[UInt8, MutUnsafeAnyOrigin],
    w_down: Pointer[UInt8, MutUnsafeAnyOrigin],
    gamma_post_attn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_pre_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_next: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_in: Pointer[Float16, MutUnsafeAnyOrigin],
    normed_next: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_next: Pointer[Float16, MutUnsafeAnyOrigin],
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    inter: Int,
    eps_post_attn: Float32,
    eps_pre_ffn: Float32,
    eps_post_ffn: Float32,
    eps_next: Float32,
    eps_in: Float32,
    n_ranks: Int,
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    next_qkv_w: Pointer[UInt8, MutUnsafeAnyOrigin],
    qkv_first: UInt32 = INVALID_UDMA_HANDLE,
) -> UInt32:
    """Runs one dense decode layer and returns the next QKV prefetch handle.

    `deferred_kv` passes the cache as a `DeferredBuffer` the kernel maps
    block by block, and `dma_kv` as a `DMAPointer` (see `KVCacheArg`); both
    are fp16 only and exclusive.
    """
    comptime assert not (
        deferred_kv and dma_kv
    ), "gemma4_dense_layer: deferred_kv and dma_kv are exclusive"
    comptime reserve = gemv_mxfp6_early_reserve_bytes[win_chunks]()
    debug_assert(
        gemv_mxfp6_early_round_fits[win_chunks](e),
        "Gemma4 dense early QKV/FFN window exceeds VTCM",
    )
    comptime if pre_norm:
        rms_norm_impl[num_cores=num_cores, multiply_before_cast=True](
            residual, normed, gamma_in, batch_size, e, eps_in, Float16(0)
        )
        global_barrier[num_cores]()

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
        win_chunks=win_chunks,
        early_qkv=early_qkv,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ](
        attn_out,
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
        qkv_first,
    )
    global_barrier[num_cores]()

    var ffn_first = gemv_mxfp6_issue_first[num_cores, win_chunks](
        w_gate_up, e, 2 * inter
    )
    if n_ranks > 1:
        if (
            Int(npu_core_idx()) == 0
            and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
        ):
            qshmem_allreduce_put_body[.float16, entry_round=entry_round](
                attn_out.as_unsafe_any_origin(),
                attn_out.as_unsafe_any_origin(),
                data,
                tcm,
                signals,
                UInt32(batch_size * e * size_of[Float16]()),
            )
    global_barrier[num_cores]()

    rms_norm_fused_residual_add_kernel[
        num_cores=num_cores,
        multiply_before_cast=True,
        vtcm_tail_reserve_bytes=reserve,
    ](
        ffn_in,
        residual_after_attn,
        attn_out,
        residual,
        gamma_post_attn,
        gamma_pre_ffn,
        batch_size,
        e,
        eps_post_attn,
        eps_pre_ffn,
        Float16(0),
        Float16(0),
    )
    global_barrier[num_cores]()
    gemv_mxfp6_early_kernel[num_cores, win_chunks](
        gate_up, ffn_in, w_gate_up, e, 2 * inter, ffn_first
    )
    global_barrier[num_cores]()
    gemv_mxfp6_kernel[
        num_cores=num_cores,
        win_chunks=win_chunks,
        fold_gelu_gate_up=True,
        gelu_scale=gelu_scale,
    ](ffn_out, gate_up, w_down, inter, e)
    global_barrier[num_cores]()

    var next_qkv_first = INVALID_UDMA_HANDLE
    comptime if next_qkv_n > 0:
        next_qkv_first = gemv_mxfp6_issue_first[num_cores, win_chunks](
            next_qkv_w, e, next_qkv_n
        )
    if n_ranks > 1:
        if (
            Int(npu_core_idx()) == 0
            and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
        ):
            qshmem_allreduce_put_body[.float16](
                ffn_out.as_unsafe_any_origin(),
                ffn_out.as_unsafe_any_origin(),
                data,
                tcm,
                signals,
                UInt32(batch_size * e * size_of[Float16]()),
            )
    global_barrier[num_cores]()

    rms_norm_fused_residual_scale_norm_kernel[
        num_cores=num_cores,
        multiply_before_cast=True,
        vtcm_tail_reserve_bytes=reserve if next_qkv_n > 0 else 0,
    ](
        normed_next,
        residual_next,
        ffn_out,
        residual_after_attn,
        gamma_post_ffn,
        gamma_next,
        layer_scalar,
        batch_size,
        e,
        eps_post_ffn,
        eps_next,
        Float16(0),
        Float16(0),
    )
    comptime if not last:
        global_barrier[num_cores]()
    return next_qkv_first


@inline(.never)
def _gemma4_dense_layer_kernel[
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    gelu_scale: Float64,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    attn_out: Pointer[Float16, MutUnsafeAnyOrigin],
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
    heads: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_out: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_up: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_after_attn: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_in: Pointer[Float16, MutUnsafeAnyOrigin],
    w_gate_up: Pointer[UInt8, MutUnsafeAnyOrigin],
    w_down: Pointer[UInt8, MutUnsafeAnyOrigin],
    gamma_post_attn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_pre_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_next: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_in: Pointer[Float16, MutUnsafeAnyOrigin],
    normed_next: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_next: Pointer[Float16, MutUnsafeAnyOrigin],
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    inter: Int,
    eps_post_attn: Float32,
    eps_pre_ffn: Float32,
    eps_post_ffn: Float32,
    eps_next: Float32,
    eps_in: Float32,
    n_ranks: Int,
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    _ = gemma4_dense_layer_body[
        num_cores=DRAGONFLY_NUM_CORES,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=False,
        pre_norm=False,
        last=True,
        entry_round=True,
        early_qkv=False,
        next_qkv_n=0,
        gelu_scale=gelu_scale,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ](
        attn_out,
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
        ffn_out,
        gate_up,
        residual,
        residual_after_attn,
        ffn_in,
        w_gate_up,
        w_down,
        gamma_post_attn,
        gamma_pre_ffn,
        gamma_post_ffn,
        gamma_next,
        layer_scalar,
        gamma_in,
        normed_next,
        residual_next,
        e,
        batch_size,
        num_layers,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
        scale,
        inter,
        eps_post_attn,
        eps_pre_ffn,
        eps_post_ffn,
        eps_next,
        eps_in,
        n_ranks,
        data,
        tcm,
        signals,
        qkv_w,
    )


def _launch_dense_layer[
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    gelu_scale: Float64,
    dma_kv: Bool = False,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _DENSE_NPTR],
    ints: StaticTuple[Int, 7],
    f32s: StaticTuple[Float32, 6],
    scale: Float16,
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    comptime kernel = _gemma4_dense_layer_kernel[
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        gelu_scale=gelu_scale,
        dma_kv=dma_kv,
    ]
    var ptr_h = List(length=_DENSE_NPTR, fill=ptrs[0])
    var ints_h = List[Int](length=7, fill=0)
    var f32_h = List[Float32](length=6, fill=0)
    var scale_h: List[Float16] = [scale]
    for i in range(_DENSE_NPTR):
        ptr_h[i] = ptrs[i]
    for i in range(7):
        ints_h[i] = ints[i]
    for i in range(6):
        f32_h[i] = f32s[i]

    def int_arg(i: Int) {imm ints_h} -> QAicJitScalarArg:
        return QAicJitScalarArg(
            UInt64(Int(ints_h.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )

    def f32_arg(i: Int) {imm f32_h} -> QAicJitScalarArg:
        return QAicJitScalarArg(
            UInt64(Int(f32_h.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Float32]()),
        )

    var scalars = List(length=_DENSE_NARGS, fill=QAicJitScalarArg(0, 0))
    var s = _DENSE_NPTR
    for i in range(5):
        scalars[s + i] = int_arg(i)
    scalars[s + 5] = f32_arg(0)
    scalars[s + 6] = QAicJitScalarArg(
        UInt64(Int(scale_h.unsafe_ptr())), UInt32(size_of[Float16]())
    )
    scalars[s + 7] = int_arg(5)
    for i in range(5):
        scalars[s + 8 + i] = f32_arg(i + 1)
    scalars[s + 13] = int_arg(6)
    _enqueue_layer_kernel[kernel](
        ctx,
        ptr_h.unsafe_ptr(),
        _DENSE_NPTR,
        scalars,
        _DENSE_NARGS,
        rank,
        n_ranks,
    )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = ptr_h^
    _ = ints_h^
    _ = f32_h^
    _ = scale_h^


def _dense_region_descs(
    ctx: DeviceContext,
    stand_in: Pointer[NoneType, MutUnsafeAnyOrigin],
    rank: UInt32,
    n_ranks: UInt32,
    region: Int,
) raises -> List[QAicBufferDescriptor]:
    """Returns the per-core descriptors of symmetric region `region` (0 data,
    1 tcm, 2 signals) for a typed deferred-KV launch.

    With ranks they name the rank's resident region. Without ranks the
    region is never read (the kernels gate on `n_ranks`), but a descriptor
    must name a live buffer, so `stand_in` stands in, mapped as its own
    tensor as `_enqueue_layer_kernel`'s no-ranks branch has it.
    """
    var desc: QAicBufferDescriptor
    if n_ranks > 1:
        var index = Int(rank)
        var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
        if region == 0:
            desc = _ar_desc(
                set[].data_bufs[index],
                UInt64(0),
                _AR_DATA_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            )
        elif region == 1:
            desc = _ar_desc(
                set[].tcm_bufs[index],
                UInt64(0),
                _AR_TCM_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            )
        else:
            desc = _ar_desc(
                set[].signal_bufs[index],
                UInt64(0),
                UInt64(4096),
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            )
    else:
        desc = _tensor_desc(ctx, stand_in)
    return List(length=DRAGONFLY_NUM_CORES, fill=desc)


def _launch_dense_layer_deferred[
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    gelu_scale: Float64,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _DENSE_NPTR],
    kv_deferred: DeferredBuffer[DType.float16],
    ints: StaticTuple[Int, 7],
    f32s: StaticTuple[Float32, 6],
    scale: Float16,
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    """One launch of `_gemma4_dense_layer_kernel` over a deferred-mapped
    cache: the typed dispatch carries the `DeferredBuffer` the
    explicit-descriptor launch cannot, with the three symmetric regions as
    per-core descriptor lists. `ptrs[7]` is never read."""
    comptime kernel = _gemma4_dense_layer_kernel[
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        gelu_scale=gelu_scale,
        deferred_kv=True,
    ]
    var compiled = ctx.compile_function[kernel]()
    var data_descs = _dense_region_descs(ctx, ptrs[2], rank, n_ranks, 0)
    var tcm_descs = _dense_region_descs(ctx, ptrs[2], rank, n_ranks, 1)
    var sig_descs = _dense_region_descs(ctx, ptrs[2], rank, n_ranks, 2)
    _enqueue_function_non_device_passable(
        ctx,
        compiled,
        ptrs[0].unsafe_bitcast[Float16](),  # attn_out
        ptrs[1].unsafe_bitcast[Float16](),  # normed
        ptrs[2].unsafe_bitcast[UInt8](),  # qkv_w
        ptrs[3].unsafe_bitcast[UInt8](),  # o_w
        ptrs[4].unsafe_bitcast[Float16](),  # freqs
        ptrs[5].unsafe_bitcast[UInt32](),  # row_offsets
        ptrs[6].unsafe_bitcast[UInt32](),  # cache_lengths
        kv_deferred,  # kv_blocks, unmapped
        ptrs[8].unsafe_bitcast[UInt32](),  # lookup_table
        ptrs[9].unsafe_bitcast[Float16](),  # q_gamma
        ptrs[10].unsafe_bitcast[Float16](),  # k_gamma
        ptrs[11].unsafe_bitcast[Float16](),  # kv_scales
        ptrs[12].unsafe_bitcast[Float16](),  # qkv
        ptrs[13].unsafe_bitcast[Float16](),  # xq
        ptrs[14].unsafe_bitcast[Float16](),  # heads
        ptrs[15].unsafe_bitcast[Float16](),  # ffn_out
        ptrs[16].unsafe_bitcast[Float16](),  # gate_up
        ptrs[17].unsafe_bitcast[Float16](),  # residual
        ptrs[18].unsafe_bitcast[Float16](),  # residual_after_attn
        ptrs[19].unsafe_bitcast[Float16](),  # ffn_in
        ptrs[20].unsafe_bitcast[UInt8](),  # w_gate_up
        ptrs[21].unsafe_bitcast[UInt8](),  # w_down
        ptrs[22].unsafe_bitcast[Float16](),  # gamma_post_attn
        ptrs[23].unsafe_bitcast[Float16](),  # gamma_pre_ffn
        ptrs[24].unsafe_bitcast[Float16](),  # gamma_post_ffn
        ptrs[25].unsafe_bitcast[Float16](),  # gamma_next
        ptrs[26].unsafe_bitcast[Float16](),  # layer_scalar
        ptrs[27].unsafe_bitcast[Float16](),  # gamma_in
        ptrs[28].unsafe_bitcast[Float16](),  # normed_next
        ptrs[29].unsafe_bitcast[Float16](),  # residual_next
        ints[0],  # e
        ints[1],  # batch_size
        ints[2],  # num_layers
        ints[3],  # max_pages_per_seq
        ints[4],  # layer_idx
        f32s[0],  # qk_norm_eps
        scale,
        ints[5],  # inter
        f32s[1],  # eps_post_attn
        f32s[2],  # eps_pre_ffn
        f32s[3],  # eps_post_ffn
        f32s[4],  # eps_next
        f32s[5],  # eps_in
        ints[6],  # n_ranks: gates the collectives, never an address
        data_descs,
        tcm_descs,
        sig_descs,
        grid_dim=Dim(DRAGONFLY_NUM_CORES),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = data_descs^
    _ = tcm_descs^
    _ = sig_descs^


@inline(.never)
def _gemma4_dense_layer_group_kernel[
    kinds: Int,
    local_n_heads: Int,
    local_head_dim: Int,
    local_n_kv_heads: Int,
    local_window: Int,
    local_interleaved: Bool,
    local_k_eq_v: Bool,
    global_n_heads: Int,
    global_head_dim: Int,
    global_n_kv_heads: Int,
    global_window: Int,
    global_interleaved: Bool,
    global_k_eq_v: Bool,
    page_size: Int,
    inter: Int,
    gelu_scale: Float64,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    attn_out: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_out: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_up: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_after_attn: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_in: Pointer[Float16, MutUnsafeAnyOrigin],
    normed_next: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_next: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs_l: Pointer[Float16, MutUnsafeAnyOrigin],
    cache_lengths_l: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks_l: KVCacheArg[DType.float16, deferred_kv, dma_kv],
    lookup_table_l: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_scales_l: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs_g: Pointer[Float16, MutUnsafeAnyOrigin],
    cache_lengths_g: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_blocks_g: KVCacheArg[DType.float16, deferred_kv, dma_kv],
    lookup_table_g: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_scales_g: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w0: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w0: Pointer[UInt8, MutUnsafeAnyOrigin],
    q_gamma0: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma0: Pointer[Float16, MutUnsafeAnyOrigin],
    w_gate_up0: Pointer[UInt8, MutUnsafeAnyOrigin],
    w_down0: Pointer[UInt8, MutUnsafeAnyOrigin],
    gamma_post_attn0: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_pre_ffn0: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post_ffn0: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_next0: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar0: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w1: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w1: Pointer[UInt8, MutUnsafeAnyOrigin],
    q_gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    w_gate_up1: Pointer[UInt8, MutUnsafeAnyOrigin],
    w_down1: Pointer[UInt8, MutUnsafeAnyOrigin],
    gamma_post_attn1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_pre_ffn1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post_ffn1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_next1: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar1: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w2: Pointer[UInt8, MutUnsafeAnyOrigin],
    o_w2: Pointer[UInt8, MutUnsafeAnyOrigin],
    q_gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    w_gate_up2: Pointer[UInt8, MutUnsafeAnyOrigin],
    w_down2: Pointer[UInt8, MutUnsafeAnyOrigin],
    gamma_post_attn2: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_pre_ffn2: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post_ffn2: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_next2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar2: Pointer[Float16, MutUnsafeAnyOrigin],
    workspace: Pointer[Float16, MutUnsafeAnyOrigin],
    e: Int,
    batch_size: Int,
    n_ranks: Int,
    num_layers_l: Int,
    max_pages_l: Int,
    num_layers_g: Int,
    max_pages_g: Int,
    layer_idx0: Int,
    layer_idx1: Int,
    layer_idx2: Int,
    qk_norm_eps: Float32,
    eps_post_attn: Float32,
    eps_pre_ffn: Float32,
    eps_post_ffn: Float32,
    eps_next: Float32,
    eps_in: Float32,
    scale_l: Float16,
    scale_g: Float16,
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    var qkv_w_ = StaticTuple[
        Pointer[UInt8, MutUnsafeAnyOrigin], _DENSE_LAYER_GROUP
    ](qkv_w0, qkv_w1, qkv_w2)
    var o_w_ = StaticTuple[
        Pointer[UInt8, MutUnsafeAnyOrigin], _DENSE_LAYER_GROUP
    ](o_w0, o_w1, o_w2)
    var q_gamma_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _DENSE_LAYER_GROUP
    ](q_gamma0, q_gamma1, q_gamma2)
    var k_gamma_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _DENSE_LAYER_GROUP
    ](k_gamma0, k_gamma1, k_gamma2)
    var w_gate_up_ = StaticTuple[
        Pointer[UInt8, MutUnsafeAnyOrigin], _DENSE_LAYER_GROUP
    ](w_gate_up0, w_gate_up1, w_gate_up2)
    var w_down_ = StaticTuple[
        Pointer[UInt8, MutUnsafeAnyOrigin], _DENSE_LAYER_GROUP
    ](w_down0, w_down1, w_down2)
    var gamma_post_attn_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _DENSE_LAYER_GROUP
    ](gamma_post_attn0, gamma_post_attn1, gamma_post_attn2)
    var gamma_pre_ffn_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _DENSE_LAYER_GROUP
    ](gamma_pre_ffn0, gamma_pre_ffn1, gamma_pre_ffn2)
    var gamma_post_ffn_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _DENSE_LAYER_GROUP
    ](gamma_post_ffn0, gamma_post_ffn1, gamma_post_ffn2)
    var gamma_next_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _DENSE_LAYER_GROUP
    ](gamma_next0, gamma_next1, gamma_next2)
    var layer_scalar_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _DENSE_LAYER_GROUP
    ](layer_scalar0, layer_scalar1, layer_scalar2)
    var layer_idx_ = StaticTuple[Int, _DENSE_LAYER_GROUP](
        layer_idx0, layer_idx1, layer_idx2
    )
    comptime local_qkv = local_n_heads * local_head_dim + (
        local_n_kv_heads * local_head_dim * (1 if local_k_eq_v else 2)
    )
    comptime global_qkv = global_n_heads * global_head_dim + (
        global_n_kv_heads * global_head_dim * (1 if global_k_eq_v else 2)
    )

    if batch_size > 1:
        comptime for j in range(_DENSE_LAYER_GROUP):
            comptime glob = ((kinds >> j) & 1) == 1
            var layer_normed = normed if j == 0 else normed_next
            var layer_residual = residual if j == 0 else residual_next
            fused_attn_mxfp6_batch_kernel[
                num_cores=DRAGONFLY_NUM_CORES,
                n_heads=global_n_heads if glob else local_n_heads,
                head_dim=global_head_dim if glob else local_head_dim,
                n_kv_heads=(global_n_kv_heads if glob else local_n_kv_heads),
                page_size=page_size,
                local_window=global_window if glob else local_window,
                interleaved=(global_interleaved if glob else local_interleaved),
                k_eq_v=global_k_eq_v if glob else local_k_eq_v,
                cache_is_int8=False,
                with_norm=False,
                with_pre_norm=False,
                deferred_kv=deferred_kv,
                dma_kv=dma_kv,
            ](
                attn_out,
                layer_normed,
                layer_normed,
                q_gamma_[j],
                qkv_w_[j],
                o_w_[j],
                freqs_g if glob else freqs_l,
                row_offsets,
                cache_lengths_g if glob else cache_lengths_l,
                kv_blocks_g if glob else kv_blocks_l,
                lookup_table_g if glob else lookup_table_l,
                q_gamma_[j],
                k_gamma_[j],
                kv_scales_g if glob else kv_scales_l,
                qkv,
                xq,
                heads,
                residual_after_attn,
                ffn_in,
                layer_residual,
                gamma_post_attn_[j],
                gamma_pre_ffn_[j],
                layer_scalar_[j],
                e,
                batch_size,
                num_layers_g if glob else num_layers_l,
                max_pages_g if glob else max_pages_l,
                layer_idx_[j],
                qk_norm_eps,
                scale_g if glob else scale_l,
                eps_post_attn,
                eps_pre_ffn,
                eps_in,
                data,
                tcm,
                signals,
                batch_size,
                workspace,
            )
            rms_norm_fused_residual_add_kernel[
                num_cores=DRAGONFLY_NUM_CORES,
                multiply_before_cast=True,
            ](
                ffn_in,
                residual_after_attn,
                attn_out,
                layer_residual,
                gamma_post_attn_[j],
                gamma_pre_ffn_[j],
                batch_size,
                e,
                eps_post_attn,
                eps_pre_ffn,
                Float16(0),
                Float16(0),
            )
            global_barrier[DRAGONFLY_NUM_CORES]()
            ffn_mxfp6_batch_allreduce_kernel[
                num_cores=DRAGONFLY_NUM_CORES,
                gelu_scale=gelu_scale,
                with_norm=True,
            ](
                ffn_out,
                gate_up,
                ffn_in,
                w_gate_up_[j],
                w_down_[j],
                residual_next,
                normed_next,
                residual_after_attn,
                gamma_post_ffn_[j],
                gamma_next_[j],
                layer_scalar_[j],
                e,
                inter,
                eps_post_ffn,
                eps_next,
                data,
                tcm,
                signals,
                batch_size,
                workspace,
            )
        return

    # The first collective needs the launch-entry handshake. Each layer
    # prefetches the next one's QKV window during its second collective.
    var qkv_first = INVALID_UDMA_HANDLE
    comptime for j in range(_DENSE_LAYER_GROUP):
        comptime glob = ((kinds >> j) & 1) == 1
        comptime has_next = j < _DENSE_LAYER_GROUP - 1
        comptime next_glob = ((kinds >> (j + 1)) & 1) == 1
        qkv_first = gemma4_dense_layer_body[
            num_cores=DRAGONFLY_NUM_CORES,
            n_heads=global_n_heads if glob else local_n_heads,
            head_dim=global_head_dim if glob else local_head_dim,
            n_kv_heads=(global_n_kv_heads if glob else local_n_kv_heads),
            page_size=page_size,
            local_window=global_window if glob else local_window,
            interleaved=(global_interleaved if glob else local_interleaved),
            k_eq_v=global_k_eq_v if glob else local_k_eq_v,
            cache_is_int8=False,
            pre_norm=False,
            last=j == _DENSE_LAYER_GROUP - 1,
            # The deferred-KV attention maps KV blocks on demand, so each
            # layer's first collective can follow a device-to-device copy in
            # flight and needs the ENTER round.
            entry_round=j == 0 or deferred_kv,
            early_qkv=j > 0,
            next_qkv_n=(
                (global_qkv if next_glob else local_qkv) if has_next else 0
            ),
            gelu_scale=gelu_scale,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ](
            attn_out,
            normed if j == 0 else normed_next,
            qkv_w_[j],
            o_w_[j],
            freqs_g if glob else freqs_l,
            row_offsets,
            cache_lengths_g if glob else cache_lengths_l,
            kv_blocks_g if glob else kv_blocks_l,
            lookup_table_g if glob else lookup_table_l,
            q_gamma_[j],
            k_gamma_[j],
            kv_scales_g if glob else kv_scales_l,
            qkv,
            xq,
            heads,
            ffn_out,
            gate_up,
            residual if j == 0 else residual_next,
            residual_after_attn,
            ffn_in,
            w_gate_up_[j],
            w_down_[j],
            gamma_post_attn_[j],
            gamma_pre_ffn_[j],
            gamma_post_ffn_[j],
            gamma_next_[j],
            layer_scalar_[j],
            gamma_post_ffn_[j],
            normed_next,
            residual_next,
            e,
            batch_size,
            num_layers_g if glob else num_layers_l,
            max_pages_g if glob else max_pages_l,
            layer_idx_[j],
            qk_norm_eps,
            scale_g if glob else scale_l,
            inter,
            eps_post_attn,
            eps_pre_ffn,
            eps_post_ffn,
            eps_next,
            eps_in,
            n_ranks,
            data,
            tcm,
            signals,
            qkv_w_[j + 1] if has_next else qkv_w_[j],
            qkv_first,
        )


def _launch_dense_layer_group[
    kinds: Int,
    local_n_heads: Int,
    local_head_dim: Int,
    local_n_kv_heads: Int,
    local_window: Int,
    local_interleaved: Bool,
    local_k_eq_v: Bool,
    global_n_heads: Int,
    global_head_dim: Int,
    global_n_kv_heads: Int,
    global_window: Int,
    global_interleaved: Bool,
    global_k_eq_v: Bool,
    page_size: Int,
    inter: Int,
    gelu_scale: Float64,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[
        StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _DENSE_NPTR],
        _DENSE_LAYER_GROUP,
    ],
    ints: StaticTuple[StaticTuple[Int, 7], _DENSE_LAYER_GROUP],
    f32s: StaticTuple[StaticTuple[Float32, 6], _DENSE_LAYER_GROUP],
    scales: StaticTuple[Float16, _DENSE_LAYER_GROUP],
    rank: UInt32,
    n_ranks: UInt32,
    kv_blocks_l: KVCacheArg[DType.float16, deferred_kv],
    kv_blocks_g: KVCacheArg[DType.float16, deferred_kv],
) raises:
    """One launch of `_gemma4_dense_layer_group_kernel` from each layer's
    `_launch_dense_layer` arguments. In pointer and DMA-KV modes the pools
    ride in `ptrs` and the explicit-descriptor launch maps them, so
    `kv_blocks_l` and `kv_blocks_g` go unread. In deferred mode the typed
    dispatch carries them as `DeferredBuffer`s and the pools' `ptrs` slots
    are never read."""
    comptime assert (
        _DENSE_GROUP_NARGS <= 128
    ), "a launch carries at most 128 arguments"
    comptime assert not (
        deferred_kv and dma_kv
    ), "gemma4_dense_layer_group: deferred_kv and dma_kv are exclusive"
    comptime kernel = _gemma4_dense_layer_group_kernel[
        kinds=kinds,
        local_n_heads=local_n_heads,
        local_head_dim=local_head_dim,
        local_n_kv_heads=local_n_kv_heads,
        local_window=local_window,
        local_interleaved=local_interleaved,
        local_k_eq_v=local_k_eq_v,
        global_n_heads=global_n_heads,
        global_head_dim=global_head_dim,
        global_n_kv_heads=global_n_kv_heads,
        global_window=global_window,
        global_interleaved=global_interleaved,
        global_k_eq_v=global_k_eq_v,
        page_size=page_size,
        inter=inter,
        gelu_scale=gelu_scale,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ]
    var l_slot = -1
    var g_slot = -1
    for j in range(_DENSE_LAYER_GROUP):
        if ((kinds >> j) & 1) == 1:
            if g_slot < 0:
                g_slot = j
        elif l_slot < 0:
            l_slot = j
    if l_slot < 0:
        l_slot = g_slot
    if g_slot < 0:
        g_slot = l_slot

    comptime local_q_dim = local_n_heads * local_head_dim
    comptime local_combined = local_q_dim + (
        local_n_kv_heads * local_head_dim * (1 if local_k_eq_v else 2)
    )
    comptime global_q_dim = global_n_heads * global_head_dim
    comptime global_combined = global_q_dim + (
        global_n_kv_heads * global_head_dim * (1 if global_k_eq_v else 2)
    )
    var hidden = ints[0][0]
    var workspace_elems = 1
    if ints[0][1] > 1:
        var local_attn = 2 * max(hidden, local_q_dim) + max(
            hidden, local_combined
        )
        var global_attn = 2 * max(hidden, global_q_dim) + max(
            hidden, global_combined
        )
        var ffn = max(hidden, inter) + max(2 * inter, hidden) + hidden
        workspace_elems = batch_crouton_grid_rows(ints[0][1]) * max(
            max(local_attn, global_attn), ffn
        )
    var workspace = ctx.enqueue_create_buffer[.float16](workspace_elems)
    if ints[0][1] > 1 and n_ranks > 1:
        # The batched collectives run the one-stage kernel, which reads its
        # payload size from header word 1 rather than taking it as an
        # argument.
        var index = Int(rank)
        var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
        var payload_elements = min(
            ints[0][1] * hidden, QSHMEM_ALLREDUCE_MAX_ELEMS
        )
        _ar_sync_header_nbytes(
            ctx,
            set[].data_bufs[index],
            Pointer(to=set[].header_nbytes[index]),
            UInt32(payload_elements * size_of[Float16]()),
            already_drained=False,
            site="gemma4_dense_group_ar_size",
            rank=index,
            drains=Pointer(to=set[].drains[index]),
        )

    var ptr_h = List(
        length=_DENSE_GROUP_NPTR,
        fill=ptrs[0][_DENSE_GROUP_SHARED_PTRS[0]],
    )
    var n = 0
    comptime for k in range(13):
        ptr_h[n] = ptrs[0][_DENSE_GROUP_SHARED_PTRS[k]]
        n += 1
    comptime for k in range(5):
        ptr_h[n] = ptrs[l_slot][_DENSE_GROUP_KIND_PTRS[k]]
        n += 1
    comptime for k in range(5):
        ptr_h[n] = ptrs[g_slot][_DENSE_GROUP_KIND_PTRS[k]]
        n += 1
    comptime for j in range(_DENSE_LAYER_GROUP):
        comptime for k in range(11):
            ptr_h[n] = ptrs[j][_DENSE_GROUP_LAYER_PTRS[k]]
            n += 1
    ptr_h[n] = (
        workspace.unsafe_ptr().as_unsafe_any_origin().unsafe_bitcast[NoneType]()
    )

    var ints_h = List[Int](length=10, fill=0)
    ints_h[0] = ints[0][0]
    ints_h[1] = ints[0][1]
    ints_h[2] = Int(n_ranks)
    ints_h[3] = ints[l_slot][2]
    ints_h[4] = ints[l_slot][3]
    ints_h[5] = ints[g_slot][2]
    ints_h[6] = ints[g_slot][3]
    for j in range(_DENSE_LAYER_GROUP):
        ints_h[7 + j] = ints[j][4]
    var f32_h = List[Float32](length=6, fill=0)
    for i in range(6):
        f32_h[i] = f32s[0][i]
    var f16_h: List[Float16] = [scales[l_slot], scales[g_slot]]
    var scalars = List(length=_DENSE_GROUP_NARGS, fill=QAicJitScalarArg(0, 0))
    for i in range(10):
        scalars[_DENSE_GROUP_NPTR + i] = QAicJitScalarArg(
            UInt64(Int(ints_h.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )
    for i in range(6):
        scalars[_DENSE_GROUP_NPTR + 10 + i] = QAicJitScalarArg(
            UInt64(Int(f32_h.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Float32]()),
        )
    for i in range(2):
        scalars[_DENSE_GROUP_NPTR + 16 + i] = QAicJitScalarArg(
            UInt64(Int(f16_h.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Float16]()),
        )
    comptime if deferred_kv:
        var compiled = ctx.compile_function[kernel]()
        var data_descs = _dense_region_descs(ctx, ptr_h[2], rank, n_ranks, 0)
        var tcm_descs = _dense_region_descs(ctx, ptr_h[2], rank, n_ranks, 1)
        var sig_descs = _dense_region_descs(ctx, ptr_h[2], rank, n_ranks, 2)
        _enqueue_function_non_device_passable(
            ctx,
            compiled,
            ptr_h[0].unsafe_bitcast[Float16](),  # attn_out
            ptr_h[1].unsafe_bitcast[Float16](),  # normed
            ptr_h[2].unsafe_bitcast[UInt32](),  # row_offsets
            ptr_h[3].unsafe_bitcast[Float16](),  # qkv
            ptr_h[4].unsafe_bitcast[Float16](),  # xq
            ptr_h[5].unsafe_bitcast[Float16](),  # heads
            ptr_h[6].unsafe_bitcast[Float16](),  # ffn_out
            ptr_h[7].unsafe_bitcast[Float16](),  # gate_up
            ptr_h[8].unsafe_bitcast[Float16](),  # residual
            ptr_h[9].unsafe_bitcast[Float16](),  # residual_after_attn
            ptr_h[10].unsafe_bitcast[Float16](),  # ffn_in
            ptr_h[11].unsafe_bitcast[Float16](),  # normed_next
            ptr_h[12].unsafe_bitcast[Float16](),  # residual_next
            ptr_h[13].unsafe_bitcast[Float16](),  # freqs_l
            ptr_h[14].unsafe_bitcast[UInt32](),  # cache_lengths_l
            kv_blocks_l,  # kv_blocks_l, unmapped
            ptr_h[16].unsafe_bitcast[UInt32](),  # lookup_table_l
            ptr_h[17].unsafe_bitcast[Float16](),  # kv_scales_l
            ptr_h[18].unsafe_bitcast[Float16](),  # freqs_g
            ptr_h[19].unsafe_bitcast[UInt32](),  # cache_lengths_g
            kv_blocks_g,  # kv_blocks_g, unmapped
            ptr_h[21].unsafe_bitcast[UInt32](),  # lookup_table_g
            ptr_h[22].unsafe_bitcast[Float16](),  # kv_scales_g
            ptr_h[23].unsafe_bitcast[UInt8](),  # qkv_w0
            ptr_h[24].unsafe_bitcast[UInt8](),  # o_w0
            ptr_h[25].unsafe_bitcast[Float16](),  # q_gamma0
            ptr_h[26].unsafe_bitcast[Float16](),  # k_gamma0
            ptr_h[27].unsafe_bitcast[UInt8](),  # w_gate_up0
            ptr_h[28].unsafe_bitcast[UInt8](),  # w_down0
            ptr_h[29].unsafe_bitcast[Float16](),  # gamma_post_attn0
            ptr_h[30].unsafe_bitcast[Float16](),  # gamma_pre_ffn0
            ptr_h[31].unsafe_bitcast[Float16](),  # gamma_post_ffn0
            ptr_h[32].unsafe_bitcast[Float16](),  # gamma_next0
            ptr_h[33].unsafe_bitcast[Float16](),  # layer_scalar0
            ptr_h[34].unsafe_bitcast[UInt8](),  # qkv_w1
            ptr_h[35].unsafe_bitcast[UInt8](),  # o_w1
            ptr_h[36].unsafe_bitcast[Float16](),  # q_gamma1
            ptr_h[37].unsafe_bitcast[Float16](),  # k_gamma1
            ptr_h[38].unsafe_bitcast[UInt8](),  # w_gate_up1
            ptr_h[39].unsafe_bitcast[UInt8](),  # w_down1
            ptr_h[40].unsafe_bitcast[Float16](),  # gamma_post_attn1
            ptr_h[41].unsafe_bitcast[Float16](),  # gamma_pre_ffn1
            ptr_h[42].unsafe_bitcast[Float16](),  # gamma_post_ffn1
            ptr_h[43].unsafe_bitcast[Float16](),  # gamma_next1
            ptr_h[44].unsafe_bitcast[Float16](),  # layer_scalar1
            ptr_h[45].unsafe_bitcast[UInt8](),  # qkv_w2
            ptr_h[46].unsafe_bitcast[UInt8](),  # o_w2
            ptr_h[47].unsafe_bitcast[Float16](),  # q_gamma2
            ptr_h[48].unsafe_bitcast[Float16](),  # k_gamma2
            ptr_h[49].unsafe_bitcast[UInt8](),  # w_gate_up2
            ptr_h[50].unsafe_bitcast[UInt8](),  # w_down2
            ptr_h[51].unsafe_bitcast[Float16](),  # gamma_post_attn2
            ptr_h[52].unsafe_bitcast[Float16](),  # gamma_pre_ffn2
            ptr_h[53].unsafe_bitcast[Float16](),  # gamma_post_ffn2
            ptr_h[54].unsafe_bitcast[Float16](),  # gamma_next2
            ptr_h[55].unsafe_bitcast[Float16](),  # layer_scalar2
            ptr_h[56].unsafe_bitcast[Float16](),  # workspace
            ints_h[0],  # e
            ints_h[1],  # batch_size
            ints_h[2],  # n_ranks: gates the collectives, never an address
            ints_h[3],  # num_layers_l
            ints_h[4],  # max_pages_l
            ints_h[5],  # num_layers_g
            ints_h[6],  # max_pages_g
            ints_h[7],  # layer_idx0
            ints_h[8],  # layer_idx1
            ints_h[9],  # layer_idx2
            f32_h[0],  # qk_norm_eps
            f32_h[1],  # eps_post_attn
            f32_h[2],  # eps_pre_ffn
            f32_h[3],  # eps_post_ffn
            f32_h[4],  # eps_next
            f32_h[5],  # eps_in
            f16_h[0],  # scale_l
            f16_h[1],  # scale_g
            data_descs,
            tcm_descs,
            sig_descs,
            grid_dim=Dim(DRAGONFLY_NUM_CORES),
            block_dim=Dim(NPU_ALL_THREADS),
        )
        _ = data_descs^
        _ = tcm_descs^
        _ = sig_descs^
    else:
        _enqueue_layer_kernel[kernel](
            ctx,
            ptr_h.unsafe_ptr(),
            _DENSE_GROUP_NPTR,
            scalars,
            _DENSE_GROUP_NARGS,
            rank,
            n_ranks,
        )
    # The launch reads these lists and the workspace only through their
    # addresses; keep them alive past the launch.
    _ = ptr_h^
    _ = ints_h^
    _ = f32_h^
    _ = f16_h^
    _ = workspace^


def _dense_layer_ptrs(
    attn_out: Pointer[Float16, MutUnsafeAnyOrigin],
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
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_out: Pointer[Float16, MutUnsafeAnyOrigin],
    gate_up: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_after_attn: Pointer[Float16, MutUnsafeAnyOrigin],
    ffn_in: Pointer[Float16, MutUnsafeAnyOrigin],
    w_gate_up: Pointer[UInt8, MutUnsafeAnyOrigin],
    w_down: Pointer[UInt8, MutUnsafeAnyOrigin],
    gamma_post_attn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_pre_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_next: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    normed_next: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_next: Pointer[Float16, MutUnsafeAnyOrigin],
) -> StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _DENSE_NPTR]:
    return StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _DENSE_NPTR](
        attn_out.unsafe_bitcast[NoneType](),
        normed.unsafe_bitcast[NoneType](),
        qkv_w.unsafe_bitcast[NoneType](),
        o_w.unsafe_bitcast[NoneType](),
        freqs.unsafe_bitcast[NoneType](),
        row_offsets.unsafe_bitcast[NoneType](),
        cache_lengths.unsafe_bitcast[NoneType](),
        kv_blocks.unsafe_bitcast[NoneType](),
        lookup_table.unsafe_bitcast[NoneType](),
        q_gamma.unsafe_bitcast[NoneType](),
        k_gamma.unsafe_bitcast[NoneType](),
        # The kv_scales slot; unread while `cache_is_int8` is False.
        kv_scales.unsafe_bitcast[NoneType](),
        qkv.unsafe_bitcast[NoneType](),
        xq.unsafe_bitcast[NoneType](),
        heads.unsafe_bitcast[NoneType](),
        ffn_out.unsafe_bitcast[NoneType](),
        gate_up.unsafe_bitcast[NoneType](),
        residual.unsafe_bitcast[NoneType](),
        residual_after_attn.unsafe_bitcast[NoneType](),
        ffn_in.unsafe_bitcast[NoneType](),
        w_gate_up.unsafe_bitcast[NoneType](),
        w_down.unsafe_bitcast[NoneType](),
        gamma_post_attn.unsafe_bitcast[NoneType](),
        gamma_pre_ffn.unsafe_bitcast[NoneType](),
        gamma_post_ffn.unsafe_bitcast[NoneType](),
        gamma_next.unsafe_bitcast[NoneType](),
        layer_scalar.unsafe_bitcast[NoneType](),
        gamma_post_ffn.unsafe_bitcast[NoneType](),
        normed_next.unsafe_bitcast[NoneType](),
        residual_next.unsafe_bitcast[NoneType](),
    )


def _execute_dense_layer[
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    interleaved: Bool,
    eps_recip: Int,
    k_eq_v: Bool,
    local_window_size: Int,
    inter: Int,
    eps_post_attn: Float32,
    eps_pre_ffn: Float32,
    eps_post_ffn: Float32,
    eps_next: Float32,
    loss_scale_recip: Int,
    rank_id: Int,
    num_ranks: Int,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    op: StaticString,
    attn_out: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    qkv: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    xq: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    heads: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    ffn_out: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    gate_up: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    residual_after_attn: TileTensor[
        mut=True, DType.float16, address_space=.generic, ...
    ],
    ffn_in: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    normed_next: TileTensor[
        mut=True, DType.float16, address_space=.generic, ...
    ],
    residual_next: TileTensor[
        mut=True, DType.float16, address_space=.generic, ...
    ],
    normed: TileTensor[DType.float16, address_space=.generic, ...],
    qkv_w: TileTensor[DType.uint16, address_space=.generic, ...],
    o_w: TileTensor[DType.uint16, address_space=.generic, ...],
    row_offsets: TileTensor[DType.uint32, address_space=.generic, ...],
    freqs: TileTensor[DType.float16, address_space=.generic, ...],
    q_gamma: TileTensor[DType.float16, address_space=.generic, ...],
    k_gamma: TileTensor[DType.float16, address_space=.generic, ...],
    kv_blocks: KVCacheArg[DType.float16, deferred_kv],
    kv_page_size: Int,
    kv_heads: Int,
    kv_head_dim: Int,
    kv_num_layers: Int,
    cache_lengths: TileTensor[DType.uint32, address_space=.generic, ...],
    lookup_table: TileTensor[DType.uint32, address_space=.generic, ...],
    layer_idx: UInt32,
    scale: Float32,
    residual: TileTensor[DType.float16, address_space=.generic, ...],
    w_gate_up: TileTensor[DType.uint16, address_space=.generic, ...],
    w_down: TileTensor[DType.uint16, address_space=.generic, ...],
    gamma_post_attn: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_pre_ffn: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_post_ffn: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_next: TileTensor[DType.float16, address_space=.generic, ...],
    layer_scalar: TileTensor[DType.float16, address_space=.generic, ...],
    ctx: DeviceContext,
) raises:
    comptime assert type_of(attn_out).rank == 2
    comptime assert type_of(qkv).rank == 2
    comptime assert type_of(xq).rank == 2
    comptime assert type_of(heads).rank == 2
    comptime assert type_of(ffn_out).rank == 2
    comptime assert type_of(gate_up).rank == 2
    comptime assert type_of(residual_after_attn).rank == 2
    comptime assert type_of(ffn_in).rank == 2
    comptime assert type_of(normed_next).rank == 2
    comptime assert type_of(residual_next).rank == 2
    comptime assert type_of(normed).rank == 2
    comptime assert type_of(qkv_w).rank == 2
    comptime assert type_of(o_w).rank == 2
    comptime assert type_of(row_offsets).rank == 1
    comptime assert type_of(freqs).rank == 2
    comptime assert type_of(q_gamma).rank == 1
    comptime assert type_of(k_gamma).rank == 1
    comptime assert type_of(cache_lengths).rank == 1
    comptime assert type_of(lookup_table).rank == 2
    comptime assert type_of(residual).rank == 2
    comptime assert type_of(w_gate_up).rank == 2
    comptime assert type_of(w_down).rank == 2
    comptime assert type_of(gamma_post_attn).rank == 1
    comptime assert type_of(gamma_pre_ffn).rank == 1
    comptime assert type_of(gamma_post_ffn).rank == 1
    comptime assert type_of(gamma_next).rank == 1
    comptime assert type_of(layer_scalar).rank == 1
    comptime local_window = local_window_size if local_window_size > 0 else 0
    comptime gelu_scale = 1.0 / Float64(loss_scale_recip)
    var rows = Int(normed.dim[0]())
    var hidden = Int(normed.dim[1]())
    if rows != 1:
        raise Error("gemma4_dense_layer requires one decode row")
    if not gemv_mxfp6_early_round_fits[MXFP6_GEMV_WIN_CHUNKS](hidden):
        raise Error(op, ": early weight window exceeds VTCM")
    _ar_require_ranks["gemma4_dense_layer"](num_ranks)
    var batch_size = Int(row_offsets.dim[0]()) - 1
    var max_pages = Int(lookup_table.dim[1]())
    if batch_size != rows:
        raise Error(op, ": row_offsets must describe every input row")
    if (
        Int(cache_lengths.dim[0]()) != batch_size
        or Int(lookup_table.dim[0]()) != batch_size
    ):
        raise Error(op, ": KV batch shapes must match row_offsets")
    check_fa_paged_table(
        op,
        batch_size,
        max_pages,
        fa_paged_max_batch[dma_kv],
        fa_paged_max_lut_pages_per_seq[dma_kv],
    )
    _check_attn_operands[
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        k_eq_v=k_eq_v,
    ](
        op,
        hidden,
        kv_page_size,
        kv_heads,
        kv_head_dim,
        Int(qkv_w.dim[0]()) * Int(qkv_w.dim[1]()) * 2,
        Int(o_w.dim[0]()) * Int(o_w.dim[1]()) * 2,
    )
    _check_mxfp6_ffn_weights(
        Int(w_gate_up.dim[0]()) * Int(w_gate_up.dim[1]()) * 2,
        Int(w_down.dim[0]()) * Int(w_down.dim[1]()) * 2,
        hidden,
        inter,
    )
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime qkv_dim = q_dim + (kv_dim if k_eq_v else 2 * kv_dim)
    if (
        attn_out.layout.shape_coord() != normed.layout.shape_coord()
        or ffn_out.layout.shape_coord() != normed.layout.shape_coord()
        or residual_after_attn.layout.shape_coord()
        != normed.layout.shape_coord()
        or ffn_in.layout.shape_coord() != normed.layout.shape_coord()
        or normed_next.layout.shape_coord() != normed.layout.shape_coord()
        or residual_next.layout.shape_coord() != normed.layout.shape_coord()
        or residual.layout.shape_coord() != normed.layout.shape_coord()
    ):
        raise Error(op, ": a [rows, hidden] tensor is off")
    if (
        Int(qkv.dim[0]()) != rows
        or Int(qkv.dim[1]()) != qkv_dim
        or Int(xq.dim[0]()) != rows
        or Int(xq.dim[1]()) != q_dim
        or Int(heads.dim[0]()) != rows
        or Int(heads.dim[1]()) != q_dim
        or Int(gate_up.dim[0]()) != rows
        or Int(gate_up.dim[1]()) != 2 * inter
    ):
        raise Error(op, ": an attention or FFN scratch tensor is off")
    if (
        Int(q_gamma.dim[0]()) != head_dim
        or Int(k_gamma.dim[0]()) != head_dim
        or Int(gamma_post_attn.dim[0]()) != hidden
        or Int(gamma_pre_ffn.dim[0]()) != hidden
        or Int(gamma_post_ffn.dim[0]()) != hidden
        or Int(gamma_next.dim[0]()) != hidden
    ):
        raise Error(op, ": a gamma tensor has the wrong length")
    if Int(layer_scalar.dim[0]()) != 1:
        raise Error(op, ": layer_scalar must have one element")
    var qp = qkv_w.unsafe_ptr().unsafe_mut_cast[True]().unsafe_bitcast[UInt8]()
    var op_ = o_w.unsafe_ptr().unsafe_mut_cast[True]().unsafe_bitcast[UInt8]()
    var wgp = (
        w_gate_up.unsafe_ptr().unsafe_mut_cast[True]().unsafe_bitcast[UInt8]()
    )
    var wdp = (
        w_down.unsafe_ptr().unsafe_mut_cast[True]().unsafe_bitcast[UInt8]()
    )
    var np = normed.unsafe_ptr().unsafe_mut_cast[True]()
    var rp = residual.unsafe_ptr().unsafe_mut_cast[True]()
    var ap = attn_out.unsafe_ptr()
    var rap = residual_after_attn.unsafe_ptr()
    var fp = ffn_in.unsafe_ptr()
    var cp = ffn_out.unsafe_ptr()
    var gp = gate_up.unsafe_ptr()
    var nnp = normed_next.unsafe_ptr()
    var rnp = residual_next.unsafe_ptr()
    var gpa = gamma_post_attn.unsafe_ptr().unsafe_mut_cast[True]()
    var gpf = gamma_pre_ffn.unsafe_ptr().unsafe_mut_cast[True]()
    var gpo = gamma_post_ffn.unsafe_ptr().unsafe_mut_cast[True]()
    var gn = gamma_next.unsafe_ptr().unsafe_mut_cast[True]()
    var ls = layer_scalar.unsafe_ptr().unsafe_mut_cast[True]()
    var lut = (
        lookup_table.as_unsafe_any_origin().unsafe_ptr().unsafe_mut_cast[True]()
    )
    # The pool's slot: its pointer, or in deferred mode a never-read
    # stand-in. No scale operand on the fp16 path; a live buffer stands in
    # as the never-read `kv_scales`: the cache in pointer mode, the lookup
    # table in deferred and DMA-KV modes, where the cache must not be a
    # plain pointer argument.
    var kv_slot = _kv_ptr_slot[deferred_kv](kv_blocks, lut)
    var scales_slot = kv_slot
    comptime if deferred_kv or dma_kv:
        scales_slot = lut.unsafe_bitcast[NoneType]()
    var ptrs = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _DENSE_NPTR](
        ap.unsafe_bitcast[NoneType](),
        np.unsafe_bitcast[NoneType](),
        qp.unsafe_bitcast[NoneType](),
        op_.unsafe_bitcast[NoneType](),
        freqs.unsafe_ptr().unsafe_mut_cast[True]().unsafe_bitcast[NoneType](),
        row_offsets.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        cache_lengths.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        kv_slot,
        lookup_table.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        q_gamma.unsafe_ptr().unsafe_mut_cast[True]().unsafe_bitcast[NoneType](),
        k_gamma.unsafe_ptr().unsafe_mut_cast[True]().unsafe_bitcast[NoneType](),
        # The kv_scales slot; unread while `cache_is_int8` is False.
        scales_slot,
        qkv.unsafe_ptr().unsafe_bitcast[NoneType](),
        xq.unsafe_ptr().unsafe_bitcast[NoneType](),
        heads.unsafe_ptr().unsafe_bitcast[NoneType](),
        cp.unsafe_bitcast[NoneType](),
        gp.unsafe_bitcast[NoneType](),
        rp.unsafe_bitcast[NoneType](),
        rap.unsafe_bitcast[NoneType](),
        fp.unsafe_bitcast[NoneType](),
        wgp.unsafe_bitcast[NoneType](),
        wdp.unsafe_bitcast[NoneType](),
        gpa.unsafe_bitcast[NoneType](),
        gpf.unsafe_bitcast[NoneType](),
        gpo.unsafe_bitcast[NoneType](),
        gn.unsafe_bitcast[NoneType](),
        ls.unsafe_bitcast[NoneType](),
        gpo.unsafe_bitcast[NoneType](),
        nnp.unsafe_bitcast[NoneType](),
        rnp.unsafe_bitcast[NoneType](),
    )
    var ints = StaticTuple[Int, 7](
        hidden,
        batch_size,
        kv_num_layers,
        max_pages,
        Int(layer_idx),
        inter,
        num_ranks,
    )
    var f32s = StaticTuple[Float32, 6](
        Float32(1) / Float32(eps_recip),
        eps_post_attn,
        eps_pre_ffn,
        eps_post_ffn,
        eps_next,
        eps_post_ffn,
    )
    comptime if deferred_kv:
        _launch_dense_layer_deferred[
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            gelu_scale=gelu_scale,
        ](
            ctx,
            ptrs,
            kv_blocks,
            ints,
            f32s,
            scale.cast[.float16](),
            UInt32(rank_id),
            UInt32(num_ranks),
        )
    else:
        _launch_dense_layer[
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            gelu_scale=gelu_scale,
            dma_kv=dma_kv,
        ](
            ctx,
            ptrs,
            ints,
            f32s,
            scale.cast[.float16](),
            UInt32(rank_id),
            UInt32(num_ranks),
        )


@extensibility.register("dense.gemma4_dense_layer", DRAGONFLY)
struct Gemma4DenseLayer:
    """One Gemma4 dense decode layer, one row, in one launch.

    Operands: the ten outputs (the four attention scratch tensors, then the
    FFN and residual tensors, ending with the next layer's `normed` and
    `residual`), the attention operands in `attention.attn_mxfp6_decode`
    order, then the residual, the FFN weights, the four norm gammas and the
    layer scalar. `deferred_kv` passes the cache as a `DeferredBuffer` the
    launch maps none of, and `dma_kv` as a `DMAPointer` (see `KVCacheArg`),
    so neither bounds the pool by what one launch can map.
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
        inter: Int,
        eps_post_attn: Float32,
        eps_pre_ffn: Float32,
        eps_post_ffn: Float32,
        eps_next: Float32,
        local_window_size: Int = -1,
        loss_scale_recip: Int = 256,
        rank_id: Int = 0,
        num_ranks: Int = 0,
        deferred_kv: Bool = False,
        dma_kv: Bool = False,
    ](
        attn_out: Some[Output & Tensor],
        qkv: Some[Output & Tensor],
        xq: Some[Output & Tensor],
        heads: Some[Output & Tensor],
        ffn_out: Some[Output & Tensor],
        gate_up: Some[Output & Tensor],
        residual_after_attn: Some[Output & Tensor],
        ffn_in: Some[Output & Tensor],
        normed_next: Some[Output & Tensor],
        residual_next: Some[Output & Tensor],
        normed: Some[Input & Tensor],
        qkv_w: Some[Input & Tensor],
        o_w: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        freqs: Some[Input & Tensor],
        q_gamma: Some[Input & Tensor],
        k_gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        scale: Float32,
        residual: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        gamma_post_attn: Some[Input & Tensor],
        gamma_pre_ffn: Some[Input & Tensor],
        gamma_post_ffn: Some[Input & Tensor],
        gamma_next: Some[Input & Tensor],
        layer_scalar: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(attn_out), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(xq), TileTensorable)
        comptime assert conforms_to(type_of(heads), TileTensorable)
        comptime assert conforms_to(type_of(ffn_out), TileTensorable)
        comptime assert conforms_to(type_of(gate_up), TileTensorable)
        comptime assert conforms_to(
            type_of(residual_after_attn), TileTensorable
        )
        comptime assert conforms_to(type_of(ffn_in), TileTensorable)
        comptime assert conforms_to(type_of(normed_next), TileTensorable)
        comptime assert conforms_to(type_of(residual_next), TileTensorable)
        comptime assert conforms_to(type_of(normed), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w), TileTensorable)
        comptime assert conforms_to(type_of(o_w), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(freqs), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(residual), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_ffn), TileTensorable)
        comptime assert conforms_to(type_of(gamma_next), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar), TileTensorable)
        comptime assert type_of(kv_blocks).rank == 6
        comptime if not ctx.target.is_accelerator():
            raise Error("gemma4_dense_layer: unsupported target")
        var kv = kv_blocks.to_tile_tensor[DType.float16]()
        var kv_blocks_arg: KVCacheArg[DType.float16, deferred_kv]
        comptime if deferred_kv:
            kv_blocks_arg = deferred_kv_blocks(kv)
        else:
            kv_blocks_arg = kv.as_unsafe_any_origin().unsafe_ptr()
        _execute_dense_layer[
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            interleaved=interleaved,
            eps_recip=eps_recip,
            k_eq_v=k_eq_v,
            local_window_size=local_window_size,
            inter=inter,
            eps_post_attn=eps_post_attn,
            eps_pre_ffn=eps_pre_ffn,
            eps_post_ffn=eps_post_ffn,
            eps_next=eps_next,
            loss_scale_recip=loss_scale_recip,
            rank_id=rank_id,
            num_ranks=num_ranks,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ](
            "gemma4_dense_layer",
            attn_out.to_tile_tensor[DType.float16](),
            qkv.to_tile_tensor[DType.float16](),
            xq.to_tile_tensor[DType.float16](),
            heads.to_tile_tensor[DType.float16](),
            ffn_out.to_tile_tensor[DType.float16](),
            gate_up.to_tile_tensor[DType.float16](),
            residual_after_attn.to_tile_tensor[DType.float16](),
            ffn_in.to_tile_tensor[DType.float16](),
            normed_next.to_tile_tensor[DType.float16](),
            residual_next.to_tile_tensor[DType.float16](),
            normed.to_tile_tensor[DType.float16](),
            qkv_w.to_tile_tensor[DType.uint16](),
            o_w.to_tile_tensor[DType.uint16](),
            row_offsets.to_tile_tensor[DType.uint32](),
            freqs.to_tile_tensor[DType.float16](),
            q_gamma.to_tile_tensor[DType.float16](),
            k_gamma.to_tile_tensor[DType.float16](),
            kv_blocks_arg,
            Int(kv.dim[3]()),
            Int(kv.dim[4]()),
            Int(kv.dim[5]()),
            Int(kv.dim[2]()),
            cache_lengths.to_tile_tensor[DType.uint32](),
            lookup_table.to_tile_tensor[DType.uint32](),
            layer_idx,
            scale,
            residual.to_tile_tensor[DType.float16](),
            w_gate_up.to_tile_tensor[DType.uint16](),
            w_down.to_tile_tensor[DType.uint16](),
            gamma_post_attn.to_tile_tensor[DType.float16](),
            gamma_pre_ffn.to_tile_tensor[DType.float16](),
            gamma_post_ffn.to_tile_tensor[DType.float16](),
            gamma_next.to_tile_tensor[DType.float16](),
            layer_scalar.to_tile_tensor[DType.float16](),
            ctx,
        )


def _check_dense_group_layer[
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    k_eq_v: Bool,
](
    op: StaticString,
    hidden: Int,
    inter: Int,
    kv_page_size: Int,
    kv_heads: Int,
    kv_head_dim: Int,
    qkv_w: TileTensor[DType.uint16, address_space=.generic, ...],
    o_w: TileTensor[DType.uint16, address_space=.generic, ...],
    q_gamma: TileTensor[DType.float16, address_space=.generic, ...],
    k_gamma: TileTensor[DType.float16, address_space=.generic, ...],
    w_gate_up: TileTensor[DType.uint16, address_space=.generic, ...],
    w_down: TileTensor[DType.uint16, address_space=.generic, ...],
    gamma_post_attn: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_pre_ffn: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_post_ffn: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_next: TileTensor[DType.float16, address_space=.generic, ...],
    layer_scalar: TileTensor[DType.float16, address_space=.generic, ...],
) raises:
    """Raises unless one layer of a group matches its declared geometry, the
    checks `_execute_dense_layer` makes for a single layer."""
    comptime assert type_of(qkv_w).rank == 2
    comptime assert type_of(o_w).rank == 2
    comptime assert type_of(q_gamma).rank == 1
    comptime assert type_of(k_gamma).rank == 1
    comptime assert type_of(w_gate_up).rank == 2
    comptime assert type_of(w_down).rank == 2
    comptime assert type_of(gamma_post_attn).rank == 1
    comptime assert type_of(gamma_pre_ffn).rank == 1
    comptime assert type_of(gamma_post_ffn).rank == 1
    comptime assert type_of(gamma_next).rank == 1
    comptime assert type_of(layer_scalar).rank == 1
    _check_attn_operands[
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        k_eq_v=k_eq_v,
    ](
        op,
        hidden,
        kv_page_size,
        kv_heads,
        kv_head_dim,
        Int(qkv_w.dim[0]()) * Int(qkv_w.dim[1]()) * 2,
        Int(o_w.dim[0]()) * Int(o_w.dim[1]()) * 2,
    )
    _check_mxfp6_ffn_weights(
        Int(w_gate_up.dim[0]()) * Int(w_gate_up.dim[1]()) * 2,
        Int(w_down.dim[0]()) * Int(w_down.dim[1]()) * 2,
        hidden,
        inter,
    )
    if (
        Int(q_gamma.dim[0]()) != head_dim
        or Int(k_gamma.dim[0]()) != head_dim
        or Int(gamma_post_attn.dim[0]()) != hidden
        or Int(gamma_pre_ffn.dim[0]()) != hidden
        or Int(gamma_post_ffn.dim[0]()) != hidden
        or Int(gamma_next.dim[0]()) != hidden
    ):
        raise Error(op, ": a gamma tensor has the wrong length")
    if Int(layer_scalar.dim[0]()) != 1:
        raise Error(op, ": layer_scalar must have one element")


@extensibility.register("dense.gemma4_dense_layer_group", DRAGONFLY)
struct Gemma4DenseLayerGroup:
    """Three consecutive Gemma4 dense decode layers in one launch.

    Operands: the ten outputs (four attention scratch tensors, sized for the
    wider layer kind, then the FFN and residual tensors), the group input
    (`normed`, `row_offsets`, `residual`), the KV cache operands and score
    scale of each layer kind (local, then global), then the eleven per-layer
    operands of each layer in order. Bit `j` of `kinds` is set when layer `j`
    is a global-attention layer.

    One row runs the single-row bodies with next-projection prefetch; more
    rows (one per sequence, up to the KV mode's `fa_paged_max_batch`) run the
    batched Crouton attention and FFN kernels, which need at least two
    ranks.

    `deferred_kv` passes both caches as `DeferredBuffer`s the launch maps
    none of, and `dma_kv` as `DMAPointer`s (see `KVCacheArg`).
    """

    @staticmethod
    def execute[
        kinds: Int,
        local_n_heads: Int,
        local_head_dim: Int,
        local_n_kv_heads: Int,
        local_interleaved: Bool,
        local_k_eq_v: Bool,
        local_window_size: Int,
        global_n_heads: Int,
        global_head_dim: Int,
        global_n_kv_heads: Int,
        global_interleaved: Bool,
        global_k_eq_v: Bool,
        global_window_size: Int,
        page_size: Int,
        eps_recip: Int,
        inter: Int,
        eps_post_attn: Float32,
        eps_pre_ffn: Float32,
        eps_post_ffn: Float32,
        eps_next: Float32,
        loss_scale_recip: Int = 256,
        rank_id: Int = 0,
        num_ranks: Int = 0,
        deferred_kv: Bool = False,
        dma_kv: Bool = False,
    ](
        attn_out: Some[Output & Tensor],
        qkv: Some[Output & Tensor],
        xq: Some[Output & Tensor],
        heads: Some[Output & Tensor],
        ffn_out: Some[Output & Tensor],
        gate_up: Some[Output & Tensor],
        residual_after_attn: Some[Output & Tensor],
        ffn_in: Some[Output & Tensor],
        normed_next: Some[Output & Tensor],
        residual_next: Some[Output & Tensor],
        normed: Some[Input & Tensor],
        row_offsets: Some[Input & Tensor],
        residual: Some[Input & Tensor],
        freqs_l: Some[Input & Tensor],
        kv_blocks_l: Some[MutableInput & Tensor],
        cache_lengths_l: Some[Input & Tensor],
        lookup_table_l: Some[Input & Tensor],
        scale_l: Float32,
        freqs_g: Some[Input & Tensor],
        kv_blocks_g: Some[MutableInput & Tensor],
        cache_lengths_g: Some[Input & Tensor],
        lookup_table_g: Some[Input & Tensor],
        scale_g: Float32,
        qkv_w0: Some[Input & Tensor],
        o_w0: Some[Input & Tensor],
        q_gamma0: Some[Input & Tensor],
        k_gamma0: Some[Input & Tensor],
        layer_idx0: UInt32,
        w_gate_up0: Some[Input & Tensor],
        w_down0: Some[Input & Tensor],
        gamma_post_attn0: Some[Input & Tensor],
        gamma_pre_ffn0: Some[Input & Tensor],
        gamma_post_ffn0: Some[Input & Tensor],
        gamma_next0: Some[Input & Tensor],
        layer_scalar0: Some[Input & Tensor],
        qkv_w1: Some[Input & Tensor],
        o_w1: Some[Input & Tensor],
        q_gamma1: Some[Input & Tensor],
        k_gamma1: Some[Input & Tensor],
        layer_idx1: UInt32,
        w_gate_up1: Some[Input & Tensor],
        w_down1: Some[Input & Tensor],
        gamma_post_attn1: Some[Input & Tensor],
        gamma_pre_ffn1: Some[Input & Tensor],
        gamma_post_ffn1: Some[Input & Tensor],
        gamma_next1: Some[Input & Tensor],
        layer_scalar1: Some[Input & Tensor],
        qkv_w2: Some[Input & Tensor],
        o_w2: Some[Input & Tensor],
        q_gamma2: Some[Input & Tensor],
        k_gamma2: Some[Input & Tensor],
        layer_idx2: UInt32,
        w_gate_up2: Some[Input & Tensor],
        w_down2: Some[Input & Tensor],
        gamma_post_attn2: Some[Input & Tensor],
        gamma_pre_ffn2: Some[Input & Tensor],
        gamma_post_ffn2: Some[Input & Tensor],
        gamma_next2: Some[Input & Tensor],
        layer_scalar2: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(attn_out), TileTensorable)
        comptime assert conforms_to(type_of(qkv), TileTensorable)
        comptime assert conforms_to(type_of(xq), TileTensorable)
        comptime assert conforms_to(type_of(heads), TileTensorable)
        comptime assert conforms_to(type_of(ffn_out), TileTensorable)
        comptime assert conforms_to(type_of(gate_up), TileTensorable)
        comptime assert conforms_to(
            type_of(residual_after_attn), TileTensorable
        )
        comptime assert conforms_to(type_of(ffn_in), TileTensorable)
        comptime assert conforms_to(type_of(normed_next), TileTensorable)
        comptime assert conforms_to(type_of(residual_next), TileTensorable)
        comptime assert conforms_to(type_of(normed), TileTensorable)
        comptime assert conforms_to(type_of(row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(residual), TileTensorable)
        comptime assert conforms_to(type_of(freqs_l), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks_l), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths_l), TileTensorable)
        comptime assert conforms_to(type_of(lookup_table_l), TileTensorable)
        comptime assert conforms_to(type_of(freqs_g), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks_g), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths_g), TileTensorable)
        comptime assert conforms_to(type_of(lookup_table_g), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w0), TileTensorable)
        comptime assert conforms_to(type_of(o_w0), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma0), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma0), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up0), TileTensorable)
        comptime assert conforms_to(type_of(w_down0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_ffn0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_next0), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar0), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w1), TileTensorable)
        comptime assert conforms_to(type_of(o_w1), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma1), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma1), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up1), TileTensorable)
        comptime assert conforms_to(type_of(w_down1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_ffn1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_next1), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar1), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w2), TileTensorable)
        comptime assert conforms_to(type_of(o_w2), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma2), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma2), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up2), TileTensorable)
        comptime assert conforms_to(type_of(w_down2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_ffn2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_next2), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar2), TileTensorable)
        comptime assert kinds >= 0 and kinds < (
            1 << _DENSE_LAYER_GROUP
        ), "kinds must have one bit per layer in the group"
        comptime assert type_of(kv_blocks_l).rank == 6
        comptime assert type_of(kv_blocks_g).rank == 6
        comptime if not ctx.target.is_accelerator():
            raise Error("gemma4_dense_layer_group: unsupported target")
        comptime op: StaticString = "gemma4_dense_layer_group"
        comptime has_local = kinds != (1 << _DENSE_LAYER_GROUP) - 1
        comptime has_global = kinds != 0
        comptime glob0 = ((kinds >> 0) & 1) == 1
        comptime glob1 = ((kinds >> 1) & 1) == 1
        comptime glob2 = ((kinds >> 2) & 1) == 1
        var normed_t = normed.to_tile_tensor[DType.float16]()
        var rows = Int(normed_t.dim[0]())
        var hidden = Int(normed_t.dim[1]())
        var batch_size = (
            Int(row_offsets.to_tile_tensor[DType.uint32]().dim[0]()) - 1
        )
        if rows < 1:
            raise Error(op, ": needs at least one row")
        if batch_size != rows:
            raise Error(op, ": row_offsets must describe one row per sequence")
        _ar_require_ranks[op](num_ranks)
        if batch_size == 1:
            if not gemv_mxfp6_early_round_fits[MXFP6_GEMV_WIN_CHUNKS](hidden):
                raise Error(op, ": early weight window exceeds VTCM")
        else:
            # The batched kernels always reduce across ranks.
            if num_ranks < 2:
                raise Error(op, ": several rows need at least two ranks")
            # The Crouton pack and unpack move whole 64-element columns.
            if (
                hidden % 64 != 0
                or (has_local and local_head_dim % 64 != 0)
                or (has_global and global_head_dim % 64 != 0)
            ):
                raise Error(
                    op, ": several rows need hidden and head_dim % 64 == 0"
                )
        comptime local_qkv = local_n_heads * local_head_dim + (
            local_n_kv_heads * local_head_dim * (1 if local_k_eq_v else 2)
        )
        comptime global_qkv = global_n_heads * global_head_dim + (
            global_n_kv_heads * global_head_dim * (1 if global_k_eq_v else 2)
        )
        comptime qkv_width = max(
            local_qkv if has_local else 0, global_qkv if has_global else 0
        )
        comptime q_width = max(
            local_n_heads * local_head_dim if has_local else 0,
            global_n_heads * global_head_dim if has_global else 0,
        )
        comptime assert type_of(qkv).rank == 2
        comptime assert type_of(xq).rank == 2
        comptime assert type_of(heads).rank == 2
        comptime assert type_of(gate_up).rank == 2
        var qkv_t = qkv.to_tile_tensor[DType.float16]()
        var xq_t = xq.to_tile_tensor[DType.float16]()
        var heads_t = heads.to_tile_tensor[DType.float16]()
        var gate_up_t = gate_up.to_tile_tensor[DType.float16]()
        if (
            Int(qkv_t.dim[0]()) != rows
            or Int(qkv_t.dim[1]()) < qkv_width
            or Int(xq_t.dim[0]()) != rows
            or Int(xq_t.dim[1]()) < q_width
            or Int(heads_t.dim[0]()) != rows
            or Int(heads_t.dim[1]()) < q_width
            or Int(gate_up_t.dim[0]()) != rows
            or Int(gate_up_t.dim[1]()) != 2 * inter
        ):
            raise Error(op, ": an attention or FFN scratch tensor is off")
        comptime assert type_of(attn_out).rank == 2
        comptime assert type_of(ffn_out).rank == 2
        comptime assert type_of(residual_after_attn).rank == 2
        comptime assert type_of(ffn_in).rank == 2
        comptime assert type_of(normed_next).rank == 2
        comptime assert type_of(residual_next).rank == 2
        comptime assert type_of(residual).rank == 2
        if (
            attn_out.to_tile_tensor[DType.float16]().layout.shape_coord()
            != normed_t.layout.shape_coord()
            or ffn_out.to_tile_tensor[DType.float16]().layout.shape_coord()
            != normed_t.layout.shape_coord()
            or residual_after_attn.to_tile_tensor[
                DType.float16
            ]().layout.shape_coord()
            != normed_t.layout.shape_coord()
            or ffn_in.to_tile_tensor[DType.float16]().layout.shape_coord()
            != normed_t.layout.shape_coord()
            or normed_next.to_tile_tensor[DType.float16]().layout.shape_coord()
            != normed_t.layout.shape_coord()
            or residual_next.to_tile_tensor[
                DType.float16
            ]().layout.shape_coord()
            != normed_t.layout.shape_coord()
            or residual.to_tile_tensor[DType.float16]().layout.shape_coord()
            != normed_t.layout.shape_coord()
        ):
            raise Error(op, ": a [rows, hidden] tensor is off")
        comptime if has_local:
            if (
                Int(cache_lengths_l.to_tile_tensor[DType.uint32]().dim[0]())
                != batch_size
                or Int(lookup_table_l.to_tile_tensor[DType.uint32]().dim[0]())
                != batch_size
            ):
                raise Error(op, ": local KV batch shapes must match rows")
            check_fa_paged_table(
                op,
                batch_size,
                Int(lookup_table_l.to_tile_tensor[DType.uint32]().dim[1]()),
                fa_paged_max_batch[dma_kv],
                fa_paged_max_lut_pages_per_seq[dma_kv],
            )
        comptime if has_global:
            if (
                Int(cache_lengths_g.to_tile_tensor[DType.uint32]().dim[0]())
                != batch_size
                or Int(lookup_table_g.to_tile_tensor[DType.uint32]().dim[0]())
                != batch_size
            ):
                raise Error(op, ": global KV batch shapes must match rows")
            check_fa_paged_table(
                op,
                batch_size,
                Int(lookup_table_g.to_tile_tensor[DType.uint32]().dim[1]()),
                fa_paged_max_batch[dma_kv],
                fa_paged_max_lut_pages_per_seq[dma_kv],
            )
        var kv_l_t = kv_blocks_l.to_tile_tensor[DType.float16]()
        var kv_g_t = kv_blocks_g.to_tile_tensor[DType.float16]()
        var kv_geom_l = StaticTuple[Int, 3](
            Int(kv_l_t.dim[3]()), Int(kv_l_t.dim[4]()), Int(kv_l_t.dim[5]())
        )
        var kv_geom_g = StaticTuple[Int, 3](
            Int(kv_g_t.dim[3]()), Int(kv_g_t.dim[4]()), Int(kv_g_t.dim[5]())
        )
        _check_dense_group_layer[
            n_heads=global_n_heads if glob0 else local_n_heads,
            head_dim=global_head_dim if glob0 else local_head_dim,
            n_kv_heads=global_n_kv_heads if glob0 else local_n_kv_heads,
            page_size=page_size,
            k_eq_v=global_k_eq_v if glob0 else local_k_eq_v,
        ](
            op,
            hidden,
            inter,
            kv_geom_g[0] if glob0 else kv_geom_l[0],
            kv_geom_g[1] if glob0 else kv_geom_l[1],
            kv_geom_g[2] if glob0 else kv_geom_l[2],
            qkv_w0.to_tile_tensor[DType.uint16](),
            o_w0.to_tile_tensor[DType.uint16](),
            q_gamma0.to_tile_tensor[DType.float16](),
            k_gamma0.to_tile_tensor[DType.float16](),
            w_gate_up0.to_tile_tensor[DType.uint16](),
            w_down0.to_tile_tensor[DType.uint16](),
            gamma_post_attn0.to_tile_tensor[DType.float16](),
            gamma_pre_ffn0.to_tile_tensor[DType.float16](),
            gamma_post_ffn0.to_tile_tensor[DType.float16](),
            gamma_next0.to_tile_tensor[DType.float16](),
            layer_scalar0.to_tile_tensor[DType.float16](),
        )
        _check_dense_group_layer[
            n_heads=global_n_heads if glob1 else local_n_heads,
            head_dim=global_head_dim if glob1 else local_head_dim,
            n_kv_heads=global_n_kv_heads if glob1 else local_n_kv_heads,
            page_size=page_size,
            k_eq_v=global_k_eq_v if glob1 else local_k_eq_v,
        ](
            op,
            hidden,
            inter,
            kv_geom_g[0] if glob1 else kv_geom_l[0],
            kv_geom_g[1] if glob1 else kv_geom_l[1],
            kv_geom_g[2] if glob1 else kv_geom_l[2],
            qkv_w1.to_tile_tensor[DType.uint16](),
            o_w1.to_tile_tensor[DType.uint16](),
            q_gamma1.to_tile_tensor[DType.float16](),
            k_gamma1.to_tile_tensor[DType.float16](),
            w_gate_up1.to_tile_tensor[DType.uint16](),
            w_down1.to_tile_tensor[DType.uint16](),
            gamma_post_attn1.to_tile_tensor[DType.float16](),
            gamma_pre_ffn1.to_tile_tensor[DType.float16](),
            gamma_post_ffn1.to_tile_tensor[DType.float16](),
            gamma_next1.to_tile_tensor[DType.float16](),
            layer_scalar1.to_tile_tensor[DType.float16](),
        )
        _check_dense_group_layer[
            n_heads=global_n_heads if glob2 else local_n_heads,
            head_dim=global_head_dim if glob2 else local_head_dim,
            n_kv_heads=global_n_kv_heads if glob2 else local_n_kv_heads,
            page_size=page_size,
            k_eq_v=global_k_eq_v if glob2 else local_k_eq_v,
        ](
            op,
            hidden,
            inter,
            kv_geom_g[0] if glob2 else kv_geom_l[0],
            kv_geom_g[1] if glob2 else kv_geom_l[1],
            kv_geom_g[2] if glob2 else kv_geom_l[2],
            qkv_w2.to_tile_tensor[DType.uint16](),
            o_w2.to_tile_tensor[DType.uint16](),
            q_gamma2.to_tile_tensor[DType.float16](),
            k_gamma2.to_tile_tensor[DType.float16](),
            w_gate_up2.to_tile_tensor[DType.uint16](),
            w_down2.to_tile_tensor[DType.uint16](),
            gamma_post_attn2.to_tile_tensor[DType.float16](),
            gamma_pre_ffn2.to_tile_tensor[DType.float16](),
            gamma_post_ffn2.to_tile_tensor[DType.float16](),
            gamma_next2.to_tile_tensor[DType.float16](),
            layer_scalar2.to_tile_tensor[DType.float16](),
        )

        var attn_out_ = attn_out.to_tile_tensor[DType.float16]().unsafe_ptr()
        var qkv_ = qkv.to_tile_tensor[DType.float16]().unsafe_ptr()
        var xq_ = xq.to_tile_tensor[DType.float16]().unsafe_ptr()
        var heads_ = heads.to_tile_tensor[DType.float16]().unsafe_ptr()
        var ffn_out_ = ffn_out.to_tile_tensor[DType.float16]().unsafe_ptr()
        var gate_up_ = gate_up.to_tile_tensor[DType.float16]().unsafe_ptr()
        var residual_after_attn_ = residual_after_attn.to_tile_tensor[
            DType.float16
        ]().unsafe_ptr()
        var ffn_in_ = ffn_in.to_tile_tensor[DType.float16]().unsafe_ptr()
        var normed_next_ = normed_next.to_tile_tensor[
            DType.float16
        ]().unsafe_ptr()
        var residual_next_ = residual_next.to_tile_tensor[
            DType.float16
        ]().unsafe_ptr()
        var normed_ = (
            normed.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var row_offsets_ = (
            row_offsets.to_tile_tensor[DType.uint32]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var residual_ = (
            residual.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var freqs_l_ = (
            freqs_l.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var freqs_g_ = (
            freqs_g.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var cache_lengths_l_ = (
            cache_lengths_l.to_tile_tensor[DType.uint32]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var cache_lengths_g_ = (
            cache_lengths_g.to_tile_tensor[DType.uint32]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var lookup_l_ = (
            lookup_table_l.to_tile_tensor[DType.uint32]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var lookup_g_ = (
            lookup_table_g.to_tile_tensor[DType.uint32]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var kv_l = kv_blocks_l.to_tile_tensor[DType.float16]()
        var kv_g = kv_blocks_g.to_tile_tensor[DType.float16]()
        var kv_l_arg: KVCacheArg[DType.float16, deferred_kv]
        var kv_g_arg: KVCacheArg[DType.float16, deferred_kv]
        comptime if deferred_kv:
            kv_l_arg = deferred_kv_blocks(kv_l)
            kv_g_arg = deferred_kv_blocks(kv_g)
        else:
            kv_l_arg = kv_l.as_unsafe_any_origin().unsafe_ptr()
            kv_g_arg = kv_g.as_unsafe_any_origin().unsafe_ptr()
        # Each pool's `ptrs` slot and `kv_scales` stand-in, as in
        # `_execute_dense_layer`'s launch.
        var kv_l_ = _kv_ptr_slot[deferred_kv](
            kv_l_arg, lookup_l_.as_unsafe_any_origin()
        ).unsafe_bitcast[Float16]()
        var kv_g_ = _kv_ptr_slot[deferred_kv](
            kv_g_arg, lookup_g_.as_unsafe_any_origin()
        ).unsafe_bitcast[Float16]()
        var scales_l_ = kv_l_
        var scales_g_ = kv_g_
        comptime if deferred_kv or dma_kv:
            scales_l_ = lookup_l_.as_unsafe_any_origin().unsafe_bitcast[
                Float16
            ]()
            scales_g_ = lookup_g_.as_unsafe_any_origin().unsafe_bitcast[
                Float16
            ]()

        var qkv_w_ = StaticTuple[Pointer[UInt8, MutUnsafeAnyOrigin], 3](
            qkv_w0.to_tile_tensor[DType.uint16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
            qkv_w1.to_tile_tensor[DType.uint16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
            qkv_w2.to_tile_tensor[DType.uint16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
        )
        var o_w_ = StaticTuple[Pointer[UInt8, MutUnsafeAnyOrigin], 3](
            o_w0.to_tile_tensor[DType.uint16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
            o_w1.to_tile_tensor[DType.uint16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
            o_w2.to_tile_tensor[DType.uint16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
        )
        var q_gamma_ = StaticTuple[Pointer[Float16, MutUnsafeAnyOrigin], 3](
            q_gamma0.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            q_gamma1.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            q_gamma2.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
        )
        var k_gamma_ = StaticTuple[Pointer[Float16, MutUnsafeAnyOrigin], 3](
            k_gamma0.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_gamma1.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k_gamma2.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
        )
        var w_gate_up_ = StaticTuple[Pointer[UInt8, MutUnsafeAnyOrigin], 3](
            w_gate_up0.to_tile_tensor[DType.uint16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
            w_gate_up1.to_tile_tensor[DType.uint16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
            w_gate_up2.to_tile_tensor[DType.uint16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
        )
        var w_down_ = StaticTuple[Pointer[UInt8, MutUnsafeAnyOrigin], 3](
            w_down0.to_tile_tensor[DType.uint16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
            w_down1.to_tile_tensor[DType.uint16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
            w_down2.to_tile_tensor[DType.uint16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[UInt8](),
        )
        var gamma_post_attn_ = StaticTuple[
            Pointer[Float16, MutUnsafeAnyOrigin], 3
        ](
            gamma_post_attn0.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma_post_attn1.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma_post_attn2.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
        )
        var gamma_pre_ffn_ = StaticTuple[
            Pointer[Float16, MutUnsafeAnyOrigin], 3
        ](
            gamma_pre_ffn0.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma_pre_ffn1.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma_pre_ffn2.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
        )
        var gamma_post_ffn_ = StaticTuple[
            Pointer[Float16, MutUnsafeAnyOrigin], 3
        ](
            gamma_post_ffn0.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma_post_ffn1.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma_post_ffn2.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
        )
        var gamma_next_ = StaticTuple[Pointer[Float16, MutUnsafeAnyOrigin], 3](
            gamma_next0.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma_next1.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma_next2.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
        )
        var layer_scalar_ = StaticTuple[
            Pointer[Float16, MutUnsafeAnyOrigin], 3
        ](
            layer_scalar0.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            layer_scalar1.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            layer_scalar2.to_tile_tensor[DType.float16]()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
        )
        var layer_idx_ = StaticTuple[Int, 3](
            Int(layer_idx0), Int(layer_idx1), Int(layer_idx2)
        )
        var ptrs = StaticTuple[
            StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _DENSE_NPTR], 3
        ](
            _dense_layer_ptrs(
                attn_out_,
                normed_,
                qkv_w_[0],
                o_w_[0],
                freqs_g_ if glob0 else freqs_l_,
                row_offsets_,
                cache_lengths_g_ if glob0 else cache_lengths_l_,
                kv_g_ if glob0 else kv_l_,
                lookup_g_ if glob0 else lookup_l_,
                q_gamma_[0],
                k_gamma_[0],
                scales_g_ if glob0 else scales_l_,
                qkv_,
                xq_,
                heads_,
                ffn_out_,
                gate_up_,
                residual_,
                residual_after_attn_,
                ffn_in_,
                w_gate_up_[0],
                w_down_[0],
                gamma_post_attn_[0],
                gamma_pre_ffn_[0],
                gamma_post_ffn_[0],
                gamma_next_[0],
                layer_scalar_[0],
                normed_next_,
                residual_next_,
            ),
            _dense_layer_ptrs(
                attn_out_,
                normed_next_,
                qkv_w_[1],
                o_w_[1],
                freqs_g_ if glob1 else freqs_l_,
                row_offsets_,
                cache_lengths_g_ if glob1 else cache_lengths_l_,
                kv_g_ if glob1 else kv_l_,
                lookup_g_ if glob1 else lookup_l_,
                q_gamma_[1],
                k_gamma_[1],
                scales_g_ if glob1 else scales_l_,
                qkv_,
                xq_,
                heads_,
                ffn_out_,
                gate_up_,
                residual_next_,
                residual_after_attn_,
                ffn_in_,
                w_gate_up_[1],
                w_down_[1],
                gamma_post_attn_[1],
                gamma_pre_ffn_[1],
                gamma_post_ffn_[1],
                gamma_next_[1],
                layer_scalar_[1],
                normed_next_,
                residual_next_,
            ),
            _dense_layer_ptrs(
                attn_out_,
                normed_next_,
                qkv_w_[2],
                o_w_[2],
                freqs_g_ if glob2 else freqs_l_,
                row_offsets_,
                cache_lengths_g_ if glob2 else cache_lengths_l_,
                kv_g_ if glob2 else kv_l_,
                lookup_g_ if glob2 else lookup_l_,
                q_gamma_[2],
                k_gamma_[2],
                scales_g_ if glob2 else scales_l_,
                qkv_,
                xq_,
                heads_,
                ffn_out_,
                gate_up_,
                residual_next_,
                residual_after_attn_,
                ffn_in_,
                w_gate_up_[2],
                w_down_[2],
                gamma_post_attn_[2],
                gamma_pre_ffn_[2],
                gamma_post_ffn_[2],
                gamma_next_[2],
                layer_scalar_[2],
                normed_next_,
                residual_next_,
            ),
        )
        var num_layers_l = Int(kv_l.dim[2]())
        var num_layers_g = Int(kv_g.dim[2]())
        var max_pages_l = Int(
            lookup_table_l.to_tile_tensor[DType.uint32]().dim[1]()
        )
        var max_pages_g = Int(
            lookup_table_g.to_tile_tensor[DType.uint32]().dim[1]()
        )
        var ints = StaticTuple[StaticTuple[Int, 7], 3](
            StaticTuple[Int, 7](
                hidden,
                batch_size,
                num_layers_g if glob0 else num_layers_l,
                max_pages_g if glob0 else max_pages_l,
                layer_idx_[0],
                inter,
                num_ranks,
            ),
            StaticTuple[Int, 7](
                hidden,
                batch_size,
                num_layers_g if glob1 else num_layers_l,
                max_pages_g if glob1 else max_pages_l,
                layer_idx_[1],
                inter,
                num_ranks,
            ),
            StaticTuple[Int, 7](
                hidden,
                batch_size,
                num_layers_g if glob2 else num_layers_l,
                max_pages_g if glob2 else max_pages_l,
                layer_idx_[2],
                inter,
                num_ranks,
            ),
        )
        var f32 = StaticTuple[Float32, 6](
            Float32(1) / Float32(eps_recip),
            eps_post_attn,
            eps_pre_ffn,
            eps_post_ffn,
            eps_next,
            eps_post_ffn,
        )
        var f32s = StaticTuple[StaticTuple[Float32, 6], 3](f32, f32, f32)
        _launch_dense_layer_group[
            kinds=kinds,
            local_n_heads=local_n_heads,
            local_head_dim=local_head_dim,
            local_n_kv_heads=local_n_kv_heads,
            local_window=local_window_size if local_window_size > 0 else 0,
            local_interleaved=local_interleaved,
            local_k_eq_v=local_k_eq_v,
            global_n_heads=global_n_heads,
            global_head_dim=global_head_dim,
            global_n_kv_heads=global_n_kv_heads,
            global_window=global_window_size if global_window_size > 0 else 0,
            global_interleaved=global_interleaved,
            global_k_eq_v=global_k_eq_v,
            page_size=page_size,
            inter=inter,
            gelu_scale=1.0 / Float64(loss_scale_recip),
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ](
            ctx,
            ptrs,
            ints,
            f32s,
            StaticTuple[Float16, 3](
                (scale_g if glob0 else scale_l).cast[.float16](),
                (scale_g if glob1 else scale_l).cast[.float16](),
                (scale_g if glob2 else scale_l).cast[.float16](),
            ),
            UInt32(rank_id),
            UInt32(num_ranks),
            kv_l_arg,
            kv_g_arg,
        )
