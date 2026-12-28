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
"""`moe.gemma4_moe_layer[.mxint8]`: a Gemma4 MoE decoder layer as
one launch.

The decode-step body of a layer is the attention composite, the
route+feed-forward composite and the tail op, with a collective after the
first two. Each of those kernels ends at a cross-core barrier and starts
from DDR, so they chain in one kernel with a barrier between, and under
qshmem the two collectives run as phases on core 0's HVX threads, the
payload size of each passed in (see `qshmem_allreduce_put_body`). The
op's outputs are the three ops' outputs, so every value the unfused graph
materializes is still owned by the graph. A layer whose rows exceed the
decode bound, or a rank count the collective cannot take, runs the three
dispatches back to back inside the op instead.
"""

from max.gpu.host import DeviceContext, Dim

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from layout import TileTensor

from qaic_max.host.qaic import (
    _enqueue_function_non_device_passable,
    qaic_launch,
    QAIC_DEV_BUF_ADDR_MODE_HSV32,
    QAIC_DEV_BUF_DEFERRED_MAP,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicBufferDescriptor,
    QAicJitScalarArg,
    qaic_get_jit_buffer,
)

from qaic_max.mapping import DeferredBuffer
from qaic_max.target import (
    is_aic100,
    npu_core_idx,
    npu_thread_idx,
    NPU_ALL_THREADS,
)
from qaic_max.dma import DMAOps, DMAPointer, DMAPointerSource
from qaic_max.qshim import INVALID_UDMA_HANDLE
from std.sys import size_of
from std.utils import StaticTuple

from .._device import DRAGONFLY
from ..attention._mha_per_tile import (
    check_fa_paged_table,
    fa_paged_max_batch,
    fa_paged_max_lut_pages_per_seq,
)
from ..fused_attn_mxfp6 import (
    _check_attn_operands,
    _fused_decode_table_fits,
    _tensor_desc,
    attn_mxfp6_decode,
    fused_attn_mxfp6_batch_body,
    fused_attn_mxfp6_decode_body,
)
from ..fused_batch_mxfp6 import (
    batch_crouton_activate,
    batch_crouton_matmul,
    batch_crouton_pack,
    batch_crouton_unpack,
)
from ..kv_cache.deferred import KVCacheArg, deferred_kv_blocks
from ..gemv_mxfp6 import (
    MXFP6_GEMV_WIN_CHUNKS,
    gemv_mxfp6_early_round_fits,
    gemv_mxfp6_issue_first,
)
from .ffn_activation import ffn_act_type, ffn_gelu_tanh
from ..gemma4_moe_route import (
    ROUTE_GEMV_MAX_ROWS,
    _VEC_W,
    gemma4_moe_route_dispatch,
    route_front_issue_weights,
)
from ..gemma4_moe_tail import (
    gemma4_moe_tail,
    gemma4_moe_tail_kernel,
    gemma4_moe_tail_one_row,
)
from ..qshmem_allreduce import (
    QSHMEM_ALLREDUCE_MAX_ELEMS,
    _AR2_DATA_BUF_BYTES,
    _AR_DATA_BUF_BYTES,
    _AR_NUM_COMPUTE_THREADS,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _ar_require_pow2,
    _qshmem_allreduce_state_for_rank,
    qshmem_allreduce_1stage_body,
    qshmem_allreduce_put_body,
)
from ..rms_norm import rms_norm, rms_norm_impl
from ..tile.batch_crouton import BATCH_CROUTON_ROWS
from ..utils import DRAGONFLY_NUM_CORES, global_barrier
from .ffn_layer_gemv import (
    _combine_expert_partials,
    ffn_layer_gemv_applies,
    ffn_layer_gemv_dispatch,
    ffn_layer_spans_applies,
    ffn_layer_spans_rows_fit,
    phase1_issue_first,
)
from .ffn_mega import (
    FFN_NUM_CORES,
    ffn_mega_combine_body,
    ffn_mega_combine_body_fits,
)
from .ffn_route_layer import (
    GEMMA4_SHARED_GEMV_MAX_ROWS,
    _route_ffn_unfused_allreduce,
    gemma4_moe_route_ffn_body,
)

comptime _NPTR: Int = 50
"""Pointer arguments of `gemma4_moe_layer_kernel`, in signature order."""
comptime _NSCALAR: Int = 22
comptime _NARGS: Int = _NPTR + _NSCALAR + 3
comptime _LAYER_CORES: Int = FFN_NUM_CORES
"""Cores every layer launch dispatches, the `num_cores` its kernel takes."""
comptime _LAYER_ROWS_MAX: Int = 8
"""The most decode rows `_layer_body[multi_row=True]` takes."""


@inline(.always)
def _allreduce_chunks[
    entry_round: Bool = False
](
    values: Pointer[Float16, MutUnsafeAnyOrigin],
    elements: Int,
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Reduces `values` in place, one collective per
    `QSHMEM_ALLREDUCE_MAX_ELEMS` chunk, as `batch_rm_allreduce` chunks it.
    Core 0's compute threads only.

    A payload of three or more chunks takes the get-based body, which lands
    in VTCM. With the put body for all three chunks, the 32-row
    feed-forward collective gave wrong sums inside the group launch on
    AI200. The same calls in a launch of their own give correct sums
    (`test_gemma4_moe_allreduce_chunks`), so the cause is not known.
    """
    var ptr = values.as_unsafe_any_origin()
    var put = elements <= 2 * QSHMEM_ALLREDUCE_MAX_ELEMS
    for off in range(0, elements, QSHMEM_ALLREDUCE_MAX_ELEMS):
        var count = min(QSHMEM_ALLREDUCE_MAX_ELEMS, elements - off)
        var chunk = ptr.unsafe_offset(off)
        var nbytes = UInt32(count * size_of[Float16]())
        if put:
            qshmem_allreduce_put_body[.float16, entry_round=entry_round](
                chunk, chunk, data, tcm, signals, nbytes
            )
        else:
            qshmem_allreduce_1stage_body[.float16](
                chunk, chunk, data, tcm, signals, nbytes
            )


def check_layer_modes[
    multi_row: Bool,
    mega_ffn: Bool,
    early_qkv: Bool,
    next_qkv_n: Int,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
    cache_is_int8: Bool = False,
]():
    """Fails compilation for a fused layer mode combination it can't run.

    Parameters:
        multi_row: Whether the layer takes 2 or more decode rows.
        mega_ffn: Whether the feed-forward is the HMX expert kernel.
        early_qkv: Whether the qkv projection's first round is issued early.
        next_qkv_n: The width of the next layer's early qkv round, or 0.
        deferred_kv: Whether the cache is a `DeferredBuffer` the kernel maps
            block by block.
        dma_kv: Whether the cache is a `DMAPointer` the kernel reads and
            writes by DMA.
        cache_is_int8: Whether the cache holds MXINT8 blocks.
    """
    comptime assert not multi_row or (
        not early_qkv and next_qkv_n == 0
    ), "the early transfers are one-row only"
    comptime assert multi_row or not mega_ffn, "mega_ffn is multi-row"
    comptime assert not deferred_kv or (
        not multi_row and not mega_ffn
    ), "the deferred-KV mode is one-row only"
    comptime assert not (
        deferred_kv and dma_kv
    ), "the deferred-KV and DMA-KV modes are exclusive"
    comptime assert not (
        (deferred_kv or dma_kv) and cache_is_int8
    ), "the deferred-KV and DMA-KV modes are fp16 only"


@inline(.always)
def _layer_body[
    S: DMAPointerSource,
    NS: DMAPointerSource,
    //,
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    E: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    next_norm: Bool,
    pre_norm: Bool,
    last: Bool,
    early_qkv: Bool = False,
    next_qkv_n: Int = 0,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
    multi_row: Bool = False,
    mega_ffn: Bool = False,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
    # The body's first collective's entry round: the deferred-KV attention
    # maps KV blocks on demand, so its collective can follow a
    # device-to-device copy in flight and needs the ENTER round.
    entry_round: Bool = False,
](
    attn_out: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: DMAPointer[Float16, NS],
    qkv_w: DMAPointer[UInt8, S],
    o_w: DMAPointer[UInt8, S],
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
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    mlp_in: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_in: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_x: Pointer[Float16, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w: DMAPointer[Float16, S],
    per_expert_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu: DMAPointer[UInt8, S],
    W_sdn: DMAPointer[UInt8, S],
    W_egu: DMAPointer[UInt8, S],
    W_edn: DMAPointer[UInt8, S],
    normed_next: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_next: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_mlp: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_moe: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_next: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_in: DMAPointer[Float16, S],
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    root: Float16,
    num_rows: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
    eps_mlp: Float32,
    eps_moe: Float32,
    eps_post_ffn: Float32,
    eps_next: Float32,
    eps_in: Float32,
    n_ranks: Int,
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
    next_qkv_w: DMAPointer[UInt8, S],
    attn_ws: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_first: UInt32 = INVALID_UDMA_HANDLE,
) -> UInt32:
    """One decoder layer: the attention composite, its collective, the
    route+feed-forward composite, its collective, the tail. Each
    `DMAPointer` argument is read or written only by DMA. With
    `n_ranks <= 1` the collective phases are skipped and the three regions
    are never read. With `pre_norm` the layer first normalizes `residual`
    by `gamma_in` into `normed` (layer 0's input norm, which no previous
    tail could produce). A layer that is not `last` in its launch ends at
    a barrier, since the next one reads what the tail's core writes.
    `@inline(.never)` on every stage is load-bearing.

    With `early_qkv` the qkv projection deals its first round as
    `gemv_mxfp6_issue_first` does, `qkv_first` being this worker's handle
    from the previous layer. With `next_qkv_n`, the width of the next
    layer's qkv projection in the same launch, the layer issues that round
    from `next_qkv_w` once the feed-forward ends, while core 0 runs the
    collective and the last core the tail, and returns the handle.

    With `multi_row` the layer takes `2 <= num_rows <= 8` decode rows, one
    per sequence (`_layer_rows_fusable`): the attention is the HMX batch
    body over `attn_ws`, the route and feed-forward phases are the
    multi-row ones with phase 2 streaming each routed slot's down tiles in
    long runs (`_layer_phase2_spans`) and the combine after it, and the
    tail runs on every core. None of the early transfers run, so no phase
    relies on VTCM another one left behind. With `mega_ffn` too it takes
    up to `BATCH_CROUTON_ROWS` rows (`_layer_rows_mega_fusable`): the route
    stops at the gather, and the feed-forward is the HMX shared MLP over
    `attn_ws`, then the HMX expert kernel with the combine over the
    partials ahead of it.

    `deferred_kv` passes the cache as a `DeferredBuffer` the kernel maps
    block by block (fp16 only).
    """
    check_layer_modes[
        multi_row,
        mega_ffn,
        early_qkv,
        next_qkv_n,
        deferred_kv,
        dma_kv,
        cache_is_int8,
    ]()
    # With `mega_ffn` the experts' combine partials lead the workspace and
    # `c` holds the shared half then the routed half, each `[rows, hidden]`.
    var ffn_ws = attn_ws
    var attn_ws_ = attn_ws
    comptime if mega_ffn:
        attn_ws_ = attn_ws.unsafe_offset(num_rows * TOP_K * hidden)
    comptime if multi_row:
        # The HMX attention packs its input with core loads, and a launch's
        # own input is mapped for DMA only, so the rows go through
        # `normed_next`, which only the tail writes.
        comptime if pre_norm:
            rms_norm_impl[num_cores=num_cores, multiply_before_cast=True](
                residual,
                normed_next,
                gamma_in,
                num_rows,
                hidden,
                eps_in,
                Float16(0),
            )
            global_barrier[num_cores]()
        elif NS == DMAPointerSource.jit_ptr:
            if Int(npu_core_idx()) == 0 and Int(npu_thread_idx()) == 0:
                _ = DMAOps.wait(
                    DMAOps.submit_linear_copy(
                        UInt32(0),
                        normed,
                        num_rows * hidden * size_of[Float16](),
                        DMAPointer(normed_next),
                        0,
                    )
                )
            global_barrier[num_cores]()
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
            with_allreduce=False,
            dma_kv=dma_kv,
        ](
            attn_out,
            normed_next,
            attn_out,
            attn_out,
            qkv_w,
            o_w,
            freqs,
            row_offsets,
            cache_lengths,
            # `check_layer_modes` keeps multi-row off the deferred cache.
            rebind[KVCacheArg[DType.float16, False, dma_kv]](kv_blocks),
            lookup_table,
            q_gamma,
            k_gamma,
            kv_scales,
            qkv,
            xq,
            heads,
            attn_out,
            attn_out,
            attn_out,
            attn_out,
            attn_out,
            attn_out,
            e,
            batch_size,
            num_layers,
            max_pages_per_seq,
            layer_idx,
            qk_norm_eps,
            scale,
            Float32(0),
            Float32(0),
            Float32(0),
            data,
            tcm,
            signals,
            num_rows,
            attn_ws_,
        )
    else:
        comptime if pre_norm:
            rms_norm_impl[num_cores=num_cores, multiply_before_cast=True](
                residual,
                normed,
                gamma_in,
                num_rows,
                hidden,
                eps_in,
                Float16(0),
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
    # On cores 1 and up the router's weight rows and then phase 1's first
    # round stream in during the collective, the rows queued first since the
    # router reads them first; core 0 runs the collective and skips both.
    var front_w = INVALID_UDMA_HANDLE
    var p1_first = INVALID_UDMA_HANDLE
    comptime if not multi_row:
        if Int(npu_core_idx()) != 0:
            front_w = route_front_issue_weights[num_cores](router_w, hidden, E)
        p1_first = phase1_issue_first[num_cores](W_sgu, hidden, inter)
    if n_ranks > 1:
        if (
            Int(npu_core_idx()) == 0
            and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
        ):
            _allreduce_chunks[entry_round=entry_round](
                attn_out, num_rows * e, data, tcm, signals
            )
        global_barrier[num_cores]()
    gemma4_moe_route_ffn_body[
        num_cores=num_cores,
        E=E,
        TOP_K=TOP_K,
        gelu_scale_s=gelu_scale_s,
        gelu_scale_e=gelu_scale_e,
        split_combine=True,
        one_row=not multi_row,
        early_p1=not multi_row,
        early_p2=not multi_row,
        act_s=act_s,
        act_e=act_e,
        route_only=mega_ffn,
    ](
        c,
        residual_out,
        mlp_in,
        expert_in,
        router_idx,
        router_weight,
        expert_start_indices,
        expert_ids,
        expert_usage_stats,
        restore_token_order,
        token_expert_order,
        expert_x,
        router_in,
        scores,
        gu_s,
        gu_e,
        attn_out,
        residual,
        gamma_post,
        gamma_ffn,
        gamma_exp,
        router_scale,
        router_w,
        per_expert_scale,
        W_sgu,
        W_sdn,
        W_egu,
        W_edn,
        root,
        num_rows,
        hidden,
        inter,
        moe_dim,
        eps_post,
        eps_ffn,
        eps_exp,
        eps_gate,
        p1_first,
        front_w,
    )
    global_barrier[num_cores]()
    comptime if mega_ffn:
        # The HMX projections cost the same at any row count, where the
        # GEMV pays one weight pass per row. The Crouton tiles reuse the
        # attention's workspace, which is dead by now.
        var leg_s = (inter + 31) // 32 * 32
        var a = attn_ws_
        var gu = a.unsafe_offset(BATCH_CROUTON_ROWS * max(hidden, leg_s))
        var cs = gu.unsafe_offset(BATCH_CROUTON_ROWS * max(2 * leg_s, hidden))
        batch_crouton_pack[num_cores](a, mlp_in, num_rows, hidden)
        global_barrier[num_cores]()
        batch_crouton_matmul[num_cores](gu, a, W_sgu, hidden, 2 * leg_s)
        global_barrier[num_cores]()
        batch_crouton_activate[num_cores, gelu_scale_s, act_s](
            a, gu, leg_s, inter
        )
        global_barrier[num_cores]()
        batch_crouton_matmul[num_cores](cs, a, W_sdn, leg_s, hidden)
        global_barrier[num_cores]()
        batch_crouton_unpack[num_cores](cs, c, num_rows, hidden)
        global_barrier[num_cores]()
        ffn_mega_combine_body[
            TOP_K=TOP_K,
            loss_scale_recip=Int(1.0 / gelu_scale_e + 0.5),
            num_cores=num_cores,
            act=act_e,
        ](
            expert_in,
            W_egu,
            W_edn,
            c.unsafe_offset(num_rows * hidden),
            ffn_ws,
            expert_start_indices,
            expert_ids,
            restore_token_order,
            router_weight,
            token_expert_order,
            E,
            hidden,
            moe_dim,
            num_rows,
        )
        global_barrier[num_cores]()
    comptime if not mega_ffn:
        _combine_expert_partials[num_cores, TOP_K](
            c, expert_in, router_weight, num_rows, hidden
        )
        if n_ranks > 1:
            # The collective reads the half every core just combined.
            global_barrier[num_cores]()
    var next_qkv_first = INVALID_UDMA_HANDLE
    comptime if next_qkv_n > 0:
        next_qkv_first = gemv_mxfp6_issue_first[num_cores](
            next_qkv_w, e, next_qkv_n
        )
    if n_ranks > 1:
        if (
            Int(npu_core_idx()) == 0
            and Int(npu_thread_idx()) < _AR_NUM_COMPUTE_THREADS
        ):
            _allreduce_chunks(c, num_rows * 2 * hidden, data, tcm, signals)
        global_barrier[num_cores]()
    else:
        # Orders the combine's stores before the tail's transfers.
        global_barrier[num_cores]()
    comptime if multi_row:
        gemma4_moe_tail_kernel[
            num_cores=num_cores,
            multiply_before_cast=True,
            next_norm=next_norm,
        ](
            normed_next,
            residual_next,
            c,
            c.unsafe_offset(num_rows * hidden if mega_ffn else hidden),
            residual_out,
            gamma_mlp,
            gamma_moe,
            gamma_post_ffn,
            gamma_next,
            layer_scalar,
            num_rows,
            hidden,
            hidden if mega_ffn else 2 * hidden,
            eps_mlp,
            eps_moe,
            eps_post_ffn,
            eps_next,
        )
    else:
        # The tail goes to the last core: core 0 runs the collectives, and
        # the launch's next one waits on core 0 finishing.
        gemma4_moe_tail_one_row[
            multiply_before_cast=True,
            next_norm=next_norm,
            tail_core=num_cores - 1,
        ](
            normed_next,
            residual_next,
            c,
            c.unsafe_offset(hidden),
            residual_out,
            gamma_mlp,
            gamma_moe,
            gamma_post_ffn,
            gamma_next,
            layer_scalar,
            hidden,
            eps_mlp,
            eps_moe,
            eps_post_ffn,
            eps_next,
        )
    comptime if not last:
        global_barrier[num_cores]()
    return next_qkv_first


@inline(.never)
def gemma4_moe_layer_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    E: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    next_norm: Bool,
    pre_norm: Bool,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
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
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    mlp_in: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_in: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx: Pointer[Int32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    expert_usage_stats: Pointer[UInt32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_x: Pointer[Float16, MutUnsafeAnyOrigin],
    router_in: Pointer[Float16, MutUnsafeAnyOrigin],
    scores: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_s: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_e: Pointer[Float16, MutUnsafeAnyOrigin],
    residual: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w: Pointer[Float16, MutUnsafeAnyOrigin],
    per_expert_scale: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_sdn: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_egu: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_edn: Pointer[UInt8, MutUnsafeAnyOrigin],
    normed_next: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_next: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_mlp: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_moe: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post_ffn: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_next: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_in: Pointer[Float16, MutUnsafeAnyOrigin],
    e: Int,
    batch_size: Int,
    num_layers: Int,
    max_pages_per_seq: Int,
    layer_idx: Int,
    qk_norm_eps: Float32,
    scale: Float16,
    root: Float16,
    num_rows: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
    eps_mlp: Float32,
    eps_moe: Float32,
    eps_post_ffn: Float32,
    eps_next: Float32,
    eps_in: Float32,
    n_ranks: Int,
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Device entry point: one `_layer_body`."""
    _ = _layer_body[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        E=E,
        TOP_K=TOP_K,
        gelu_scale_s=gelu_scale_s,
        gelu_scale_e=gelu_scale_e,
        next_norm=next_norm,
        pre_norm=pre_norm,
        last=True,
        act_s=act_s,
        act_e=act_e,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
        entry_round=deferred_kv,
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
        c,
        residual_out,
        mlp_in,
        expert_in,
        router_idx,
        router_weight,
        expert_start_indices,
        expert_ids,
        expert_usage_stats,
        restore_token_order,
        token_expert_order,
        expert_x,
        router_in,
        scores,
        gu_s,
        gu_e,
        residual,
        gamma_post,
        gamma_ffn,
        gamma_exp,
        router_scale,
        router_w,
        per_expert_scale,
        W_sgu,
        W_sdn,
        W_egu,
        W_edn,
        normed_next,
        residual_next,
        gamma_mlp,
        gamma_moe,
        gamma_post_ffn,
        gamma_next,
        layer_scalar,
        gamma_in,
        e,
        batch_size,
        num_layers,
        max_pages_per_seq,
        layer_idx,
        qk_norm_eps,
        scale,
        root,
        num_rows,
        hidden,
        inter,
        moe_dim,
        eps_post,
        eps_ffn,
        eps_exp,
        eps_gate,
        eps_mlp,
        eps_moe,
        eps_post_ffn,
        eps_next,
        eps_in,
        n_ranks,
        data,
        tcm,
        signals,
        qkv_w,
        attn_out,
    )


# Coalesce same-buffer pointer arguments while the merged span wastes at most
# this many bytes over the members' own extents.
comptime _COALESCE_SLACK_BYTES: UInt64 = 8 << 20


def _coalesce_layer_descs(
    ctx: DeviceContext,
    ptrs: ImmPointer[Pointer[NoneType, MutUnsafeAnyOrigin], _],
    nptr: Int,
    one: MutPointer[QAicBufferDescriptor, _],
    fix: Pointer[UInt32, MutUnsafeUntrackedOrigin],
) raises:
    """Fills `one[0:nptr]` and the rebase table `fix` for a packed launch; see
    `_enqueue_layer_kernel`."""
    var first = qaic_get_jit_buffer(ctx, ptrs[])
    var bufs = List(length=nptr, fill=first[0])
    var offs = List(length=nptr, fill=first[1])
    var ends = List(length=nptr, fill=first[2])
    var order = List(length=nptr, fill_with=lambda (i: Int) -> Int: i)
    for i in range(1, nptr):
        var b = qaic_get_jit_buffer(ctx, ptrs.unsafe_offset(i)[])
        bufs[i] = b[0]
        offs[i] = b[1]
        ends[i] = b[2]
    # Insertion sort by (buffer, offset); nptr is at most a few dozen.
    for i in range(1, nptr):
        var k = order[i]
        var j = i - 1
        while j >= 0:
            var o = order[j]
            var kb = Int(bufs[k])
            var ob = Int(bufs[o])
            if ob < kb or (ob == kb and offs[o] <= offs[k]):
                break
            order[j + 1] = o
            j -= 1
        order[j + 1] = k
    var g = 0
    while g < nptr:
        var lead = order[g]
        var start = offs[lead]
        var end = ends[lead]
        var total = end - start
        var h = g + 1
        while h < nptr:
            var m = order[h]
            if Int(bufs[m]) != Int(bufs[lead]):
                break
            var new_end = max(end, ends[m])
            var new_total = total + (ends[m] - offs[m])
            if new_end - start > new_total + _COALESCE_SLACK_BYTES or offs[
                m
            ] - start > UInt64(0xFFFFFFFF):
                break
            end = new_end
            total = new_total
            h += 1
        one.unsafe_offset(lead)[] = _ar_desc(
            bufs[lead], start, end - start, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        fix.unsafe_offset(2 * lead)[] = UInt32(0xFFFFFFFF)
        fix.unsafe_offset(2 * lead + 1)[] = 0
        for q in range(g + 1, h):
            var m = order[q]
            one.unsafe_offset(m)[] = QAicBufferDescriptor(
                bufs[m],
                UInt64(0),
                UInt64(0),
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
                QAIC_DEV_BUF_DEFERRED_MAP,
                QAIC_DEV_BUF_ADDR_MODE_HSV32,
            )
            fix.unsafe_offset(2 * m)[] = UInt32(lead)
            fix.unsafe_offset(2 * m + 1)[] = UInt32(offs[m] - start)
        g = h


def _enqueue_layer_kernel[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    kernel: def(*args: *declared_arg_types) thin -> None,
](
    ctx: DeviceContext,
    ptrs: ImmPointer[Pointer[NoneType, MutUnsafeAnyOrigin], _],
    nptr: Int,
    scalars: ImmSpan[QAicJitScalarArg, _],
    nargs: Int,
    rank: UInt32,
    n_ranks: UInt32,
    two_stage_data: Bool = False,
    fix_addr: Int = 0,
) raises:
    """Enqueues a layer kernel on every core via explicit-descriptor dispatch.
    Without ranks `ptrs[2]` stands in for the regions (zero-length fails).
    `fix_addr`: packed glm53 rebase table."""
    var one = List(length=nargs, fill=_tensor_desc(ctx, ptrs[]))
    if fix_addr != 0:
        _coalesce_layer_descs(
            ctx,
            ptrs,
            nptr,
            one.unsafe_ptr(),
            Pointer[UInt32, MutUnsafeUntrackedOrigin](
                unsafe_from_address=fix_addr
            ),
        )
    else:
        for i in range(1, nptr):
            one[i] = _tensor_desc(ctx, ptrs.unsafe_offset(i)[])
    if n_ranks > 1:
        var index = Int(rank)
        var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
        var region_data = set[].data_bufs[index]
        var region_bytes = _AR_DATA_BUF_BYTES
        if two_stage_data:
            region_data = set[].data2_bufs[index]
            region_bytes = _AR2_DATA_BUF_BYTES
        for i in range(nptr, nargs - 3):
            one[i] = _ar_desc(
                region_data,
                UInt64(0),
                UInt64(0),
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            )
        one[nargs - 3] = _ar_desc(
            region_data,
            UInt64(0),
            region_bytes,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        one[nargs - 2] = _ar_desc(
            set[].tcm_bufs[index],
            UInt64(0),
            _AR_TCM_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        one[nargs - 1] = _ar_desc(
            set[].signal_bufs[index],
            UInt64(0),
            UInt64(4096),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
    else:
        # No ranks: `ptrs[2]` stands in for the three unread regions, since a
        # zero-length mapping is not a buffer the runtime will hand a kernel.
        # It is mapped as its own tensor, not as a fixed window: it can be
        # smaller than a page (the group kernel's row offsets at batch 1).
        var cb = qaic_get_jit_buffer(ctx, ptrs.unsafe_offset(2)[])
        for i in range(nptr, nargs - 3):
            one[i] = _ar_desc(
                cb[0],
                UInt64(0),
                UInt64(0),
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            )
        var stand_in = _tensor_desc(ctx, ptrs.unsafe_offset(2)[])
        for i in range(nargs - 3, nargs):
            one[i] = stand_in
    var descs = List(
        length=nargs * _LAYER_CORES,
        fill_with=lambda (i: Int) {
            imm one, imm nargs
        } -> QAicBufferDescriptor: one[i % nargs],
    )
    qaic_launch[kernel](
        ctx,
        descs.unsafe_ptr(),
        nargs,
        _LAYER_CORES,
        UInt32(NPU_ALL_THREADS),
        scalar_args=scalars,
    )


def _layer_launch[
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    E: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    next_norm: Bool,
    pre_norm: Bool,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
    dma_kv: Bool = False,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR],
    ints: StaticTuple[Int, 9],
    f32s: StaticTuple[Float32, 10],
    f16s: StaticTuple[Float16, 2],
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    """One launch of `gemma4_moe_layer_kernel`. `ptrs` holds the 50
    pointer arguments in signature order; the scalars arrive grouped by type
    and are laid out in signature order here: `ints` = (e, batch_size,
    num_layers, max_pages_per_seq, layer_idx, num_rows, hidden, inter,
    moe_dim), `f32s` = (qk_norm_eps, eps_post, eps_ffn, eps_exp, eps_gate,
    eps_mlp, eps_moe, eps_post_ffn, eps_next, eps_in), `f16s` = (scale,
    root)."""
    comptime kernel = gemma4_moe_layer_kernel[
        num_cores=_LAYER_CORES,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        E=E,
        TOP_K=TOP_K,
        gelu_scale_s=gelu_scale_s,
        gelu_scale_e=gelu_scale_e,
        next_norm=next_norm,
        pre_norm=pre_norm,
        act_s=act_s,
        act_e=act_e,
        dma_kv=dma_kv,
    ]
    var ints_h = List[Int](length=10, fill=0)
    for i in range(9):
        ints_h[i] = ints[i]
    ints_h[9] = Int(n_ranks)
    var f32_h = List(
        length=10, fill_with=lambda (i: Int) {imm f32s} -> Float32: f32s[i]
    )
    var f16_h: List[Float16] = [f16s[0], f16s[1]]
    var ptr_h = List(length=_NPTR, fill=ptrs[0])
    for i in range(_NPTR):
        ptr_h[i] = ptrs[i]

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

    def f16_arg(i: Int) {imm f16_h} -> QAicJitScalarArg:
        return QAicJitScalarArg(
            UInt64(Int(f16_h.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Float16]()),
        )

    # Scalar slots in signature order: e, batch_size, num_layers,
    # max_pages_per_seq, layer_idx, qk_norm_eps, scale, root, num_rows,
    # hidden, inter, moe_dim, eps x9, n_ranks.
    var scalars = List(length=_NARGS, fill=QAicJitScalarArg(0, 0))
    var s = _NPTR
    for i in range(5):
        scalars[s + i] = int_arg(i)
    scalars[s + 5] = f32_arg(0)
    scalars[s + 6] = f16_arg(0)
    scalars[s + 7] = f16_arg(1)
    for i in range(4):
        scalars[s + 8 + i] = int_arg(5 + i)
    for i in range(9):
        scalars[s + 12 + i] = f32_arg(1 + i)
    scalars[s + 21] = int_arg(9)
    _enqueue_layer_kernel[kernel](
        ctx, ptr_h.unsafe_ptr(), _NPTR, scalars, _NARGS, rank, n_ranks
    )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = ints_h^
    _ = f32_h^
    _ = f16_h^


@inline(.always)
def _kv_ptr_slot[
    deferred_kv: Bool
](
    kv_blocks: KVCacheArg[DType.float16, deferred_kv],
    standin: Pointer[UInt32, MutUnsafeAnyOrigin],
) -> Pointer[NoneType, MutUnsafeAnyOrigin]:
    """The `ptrs` slot of the paged pool: the pool's own pointer, or in
    deferred mode a never-read stand-in -- the deferred paths take the
    `DeferredBuffer` separately and never read `ptrs[7]`."""
    comptime if deferred_kv:
        return standin.unsafe_bitcast[NoneType]()
    else:
        return kv_blocks.unsafe_bitcast[NoneType]()


def _layer_launch_deferred[
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    E: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    next_norm: Bool,
    pre_norm: Bool,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR],
    kv_deferred: DeferredBuffer[DType.float16],
    ints: StaticTuple[Int, 9],
    f32s: StaticTuple[Float32, 10],
    f16s: StaticTuple[Float16, 2],
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    """One launch of `gemma4_moe_layer_kernel` over a deferred-mapped cache:
    the typed dispatch carries the `DeferredBuffer` the explicit-descriptor
    launch cannot, with the three symmetric regions as per-core descriptor
    lists -- the rank's resident regions with ranks, never read without
    them (the kernel gates on `n_ranks`, never on an address)."""
    comptime assert not cache_is_int8, "gemma4_moe_layer deferred: fp16 KV only"
    comptime kernel = gemma4_moe_layer_kernel[
        num_cores=_LAYER_CORES,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        local_window=local_window,
        interleaved=interleaved,
        k_eq_v=k_eq_v,
        cache_is_int8=cache_is_int8,
        E=E,
        TOP_K=TOP_K,
        gelu_scale_s=gelu_scale_s,
        gelu_scale_e=gelu_scale_e,
        next_norm=next_norm,
        pre_norm=pre_norm,
        act_s=act_s,
        act_e=act_e,
        deferred_kv=True,
    ]
    var compiled = ctx.compile_function[kernel]()
    var data_descs: List[QAicBufferDescriptor]
    var tcm_descs: List[QAicBufferDescriptor]
    var sig_descs: List[QAicBufferDescriptor]
    if n_ranks > 1:
        var index = Int(rank)
        var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
        data_descs = List(
            length=_LAYER_CORES,
            fill=_ar_desc(
                set[].data_bufs[index],
                UInt64(0),
                _AR_DATA_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
        )
        tcm_descs = List(
            length=_LAYER_CORES,
            fill=_ar_desc(
                set[].tcm_bufs[index],
                UInt64(0),
                _AR_TCM_BUF_BYTES,
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
        )
        sig_descs = List(
            length=_LAYER_CORES,
            fill=_ar_desc(
                set[].signal_bufs[index],
                UInt64(0),
                UInt64(4096),
                QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            ),
        )
    else:
        # No ranks: never read, but a descriptor must name a live buffer.
        # `ptrs[2]` stands in, mapped as its own tensor as
        # `_enqueue_layer_kernel`'s no-ranks branch has it.
        var stand_in = _tensor_desc(ctx, ptrs[2])
        data_descs = List(length=_LAYER_CORES, fill=stand_in)
        tcm_descs = List(length=_LAYER_CORES, fill=stand_in)
        sig_descs = List(length=_LAYER_CORES, fill=stand_in)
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
        ptrs[15].unsafe_bitcast[Float16](),  # c
        ptrs[16].unsafe_bitcast[Float16](),  # residual_out
        ptrs[17].unsafe_bitcast[Float16](),  # mlp_in
        ptrs[18].unsafe_bitcast[Float16](),  # expert_in
        ptrs[19].unsafe_bitcast[Int32](),  # router_idx
        ptrs[20].unsafe_bitcast[Float16](),  # router_weight
        ptrs[21].unsafe_bitcast[UInt32](),  # expert_start_indices
        ptrs[22].unsafe_bitcast[Int32](),  # expert_ids
        ptrs[23].unsafe_bitcast[UInt32](),  # expert_usage_stats
        ptrs[24].unsafe_bitcast[UInt32](),  # restore_token_order
        ptrs[25].unsafe_bitcast[UInt32](),  # token_expert_order
        ptrs[26].unsafe_bitcast[Float16](),  # expert_x
        ptrs[27].unsafe_bitcast[Float16](),  # router_in
        ptrs[28].unsafe_bitcast[Float16](),  # scores
        ptrs[29].unsafe_bitcast[Float16](),  # gu_s
        ptrs[30].unsafe_bitcast[Float16](),  # gu_e
        ptrs[31].unsafe_bitcast[Float16](),  # residual
        ptrs[32].unsafe_bitcast[Float16](),  # gamma_post
        ptrs[33].unsafe_bitcast[Float16](),  # gamma_ffn
        ptrs[34].unsafe_bitcast[Float16](),  # gamma_exp
        ptrs[35].unsafe_bitcast[Float16](),  # router_scale
        ptrs[36].unsafe_bitcast[Float16](),  # router_w
        ptrs[37].unsafe_bitcast[Float16](),  # per_expert_scale
        ptrs[38].unsafe_bitcast[UInt8](),  # W_sgu
        ptrs[39].unsafe_bitcast[UInt8](),  # W_sdn
        ptrs[40].unsafe_bitcast[UInt8](),  # W_egu
        ptrs[41].unsafe_bitcast[UInt8](),  # W_edn
        ptrs[42].unsafe_bitcast[Float16](),  # normed_next
        ptrs[43].unsafe_bitcast[Float16](),  # residual_next
        ptrs[44].unsafe_bitcast[Float16](),  # gamma_mlp
        ptrs[45].unsafe_bitcast[Float16](),  # gamma_moe
        ptrs[46].unsafe_bitcast[Float16](),  # gamma_post_ffn
        ptrs[47].unsafe_bitcast[Float16](),  # gamma_next
        ptrs[48].unsafe_bitcast[Float16](),  # layer_scalar
        ptrs[49].unsafe_bitcast[Float16](),  # gamma_in
        ints[0],  # e
        ints[1],  # batch_size
        ints[2],  # num_layers
        ints[3],  # max_pages_per_seq
        ints[4],  # layer_idx
        f32s[0],  # qk_norm_eps
        f16s[0],  # scale
        f16s[1],  # root
        ints[5],  # num_rows
        ints[6],  # hidden
        ints[7],  # inter
        ints[8],  # moe_dim
        f32s[1],  # eps_post
        f32s[2],  # eps_ffn
        f32s[3],  # eps_exp
        f32s[4],  # eps_gate
        f32s[5],  # eps_mlp
        f32s[6],  # eps_moe
        f32s[7],  # eps_post_ffn
        f32s[8],  # eps_next
        f32s[9],  # eps_in
        Int(n_ranks),  # n_ranks: gates the collectives, never an address
        data_descs,
        tcm_descs,
        sig_descs,
        grid_dim=Dim(_LAYER_CORES),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = data_descs^
    _ = tcm_descs^
    _ = sig_descs^


def _layer_fusable(
    num_rows: Int,
    num_experts: Int,
    top_k: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
) -> Bool:
    """Whether a layer runs as one launch: a one-row decode step, the
    feed-forward within its GEMV bounds, every early transfer clear of what
    runs while it is in flight, the collectives within one slot."""
    return (
        num_rows == 1
        and num_rows <= ROUTE_GEMV_MAX_ROWS
        and ffn_layer_gemv_applies(
            FFN_NUM_CORES, num_experts, num_rows, top_k, hidden, inter, moe_dim
        )
        and ffn_layer_spans_applies(
            FFN_NUM_CORES, num_experts, num_rows, top_k, hidden, inter, moe_dim
        )
        and gemv_mxfp6_early_round_fits[MXFP6_GEMV_WIN_CHUNKS](hidden)
        and num_rows * 2 * hidden <= QSHMEM_ALLREDUCE_MAX_ELEMS
    )


def _layer_rows_fusable(
    num_rows: Int,
    batch_size: Int,
    num_experts: Int,
    top_k: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    max_pages_per_seq: Int,
) -> Bool:
    """Whether a decode step of 2 to 8 rows runs `_layer_body[multi_row=True]`
    as one launch: one row per sequence, the route and feed-forward within
    their multi-row GEMV bounds, the attention within the HMX batch body's
    bounds, the collectives within one slot. `max_pages_per_seq` is the
    widest page-table row of the layers the launch runs."""
    return (
        2 <= num_rows <= _LAYER_ROWS_MAX
        and num_rows == batch_size
        and num_rows <= ROUTE_GEMV_MAX_ROWS
        and ffn_layer_gemv_applies(
            FFN_NUM_CORES, num_experts, num_rows, top_k, hidden, inter, moe_dim
        )
        and ffn_layer_spans_rows_fit(
            FFN_NUM_CORES, num_experts, num_rows, top_k, hidden, inter, moe_dim
        )
        and max_pages_per_seq <= 1024
        and hidden % 64 == 0
        and num_rows * 2 * hidden <= QSHMEM_ALLREDUCE_MAX_ELEMS
    )


def _layer_rows_ranks_ok(n_ranks: Int) -> Bool:
    """Whether a multi-row launch may run at `n_ranks`. On AIC100 the first
    put collective of a queued multi-row launch gave wrong sums in about
    half the runs. The put body's entry round removes that there but hangs
    the model on AIC200, so AIC100 keeps the unfused path wherever the
    launch has collectives."""
    return n_ranks <= 1 or not is_aic100()


def _layer_rows_mega_min(n_ranks: Int) -> Int:
    """The fewest rows `_layer_rows_mega_fusable` steps run as
    `_layer_body[mega_ffn=True]` where `_layer_rows_fusable` takes them too.
    The HMX expert kernel's cost per active expert is flat in rows, so it
    passes the multi-row GEMV feed-forward only where each rank's experts are
    narrow; on wider ranks the GEMV feed-forward stays ahead to its row
    limit."""
    return 6 if n_ranks >= 4 else _LAYER_ROWS_MAX + 1


def _layer_rows_mega_fusable[
    TOP_K: Int
](
    num_rows: Int,
    batch_size: Int,
    num_experts: Int,
    hidden: Int,
    moe_dim: Int,
    max_pages_per_seq: Int,
) -> Bool:
    """Whether a decode step of 2 or more rows can run
    `_layer_body[multi_row=True, mega_ffn=True]` as one launch: one row
    per sequence within the HMX Crouton tile, and the experts at a tile
    point the HMX kernel fits. Above `ROUTE_GEMV_MAX_ROWS` rows the launch
    still scores the router with the GEMV, where the unfused graph uses the
    HMX matmul, so a near-tie can route a row to a different expert than
    the unfused graph does."""
    return (
        2 <= num_rows <= BATCH_CROUTON_ROWS
        and num_rows == batch_size
        and max_pages_per_seq <= 1024
        and hidden % 64 == 0
        and ffn_mega_combine_body_fits[TOP_K](
            FFN_NUM_CORES, num_experts, num_rows, hidden, moe_dim
        )
    )


def _layer_unfused[
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    local_window: Int,
    interleaved: Bool,
    k_eq_v: Bool,
    cache_is_int8: Bool,
    E: Int,
    TOP_K: Int,
    loss_scale_recip_shared: Int,
    loss_scale_recip_moe: Int,
    next_norm: Bool,
    pre_norm: Bool,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR],
    ints: StaticTuple[Int, 9],
    f32s: StaticTuple[Float32, 10],
    f16s: StaticTuple[Float16, 2],
    rank_id: Int,
    num_ranks: Int,
    # The paged pool, taken separately from `ptrs[7]` (which holds a
    # never-read stand-in in deferred mode): a `DeferredBuffer` there, so
    # the attention dispatch maps none of it.
    kv_blocks: KVCacheArg[DType.float16, deferred_kv],
) raises:
    """The layer as the three ops' own dispatches, over `_layer_launch`'s
    arguments, each collective as the stand-alone qshmem collective when
    there are ranks. With `pre_norm` the input norm runs first into
    `normed_next` (`ptrs[1]`), which the tail overwrites only at the
    end."""

    @__allow_legacy_any_origin_fields
    def f16(i: Int) {imm ptrs} -> Pointer[Float16, MutUnsafeAnyOrigin]:
        return ptrs[i].unsafe_bitcast[Float16]()

    @__allow_legacy_any_origin_fields
    def u8(i: Int) {imm ptrs} -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        return ptrs[i].unsafe_bitcast[UInt8]()

    @__allow_legacy_any_origin_fields
    def u32(i: Int) {imm ptrs} -> Pointer[UInt32, MutUnsafeAnyOrigin]:
        return ptrs[i].unsafe_bitcast[UInt32]()

    @__allow_legacy_any_origin_fields
    def i32(i: Int) {imm ptrs} -> Pointer[Int32, MutUnsafeAnyOrigin]:
        return ptrs[i].unsafe_bitcast[Int32]()

    var e = ints[0]
    var num_rows = ints[5]
    var hidden = ints[6]
    var inter = ints[7]
    var moe_dim = ints[8]
    comptime if pre_norm:
        rms_norm[num_cores=DRAGONFLY_NUM_CORES, multiply_before_cast=True](
            f16(31),
            f16(1),
            f16(49),
            num_rows,
            hidden,
            f32s[9],
            Float16(0),
            ctx,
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
        cache_is_int8=cache_is_int8,
        deferred_kv=deferred_kv,
        dma_kv=dma_kv,
    ](
        f16(0),
        f16(12),
        f16(13),
        f16(14),
        f16(1),
        u8(2),
        u8(3),
        f16(4),
        u32(5),
        u32(6),
        kv_blocks,
        u32(8),
        f16(9),
        f16(10),
        f16(11),
        num_rows,
        e,
        ints[1],
        ints[2],
        ints[3],
        ints[4],
        f32s[0],
        f16s[0],
        ctx,
        UInt32(rank_id),
        UInt32(num_ranks),
    )
    gemma4_moe_route_dispatch[E=E, TOP_K=TOP_K](
        ctx,
        f16(16),
        f16(17),
        f16(18),
        i32(19),
        f16(20),
        u32(21),
        i32(22),
        u32(23),
        u32(24),
        u32(25),
        f16(26),
        f16(27),
        f16(28),
        f16(0),
        f16(31),
        f16(32),
        f16(33),
        f16(34),
        f16(35),
        f16(36),
        f16(37),
        f16s[1],
        num_rows,
        hidden,
        f32s[1],
        f32s[2],
        f32s[3],
        f32s[4],
    )
    ffn_layer_gemv_dispatch[
        TOP_K=TOP_K,
        loss_scale_recip_s=loss_scale_recip_shared,
        loss_scale_recip_e=loss_scale_recip_moe,
        num_cores=FFN_NUM_CORES,
        act_s=act_s,
        act_e=act_e,
        shared_gemv_max_rows=GEMMA4_SHARED_GEMV_MAX_ROWS,
    ](
        ctx,
        f16(15),
        f16(17),
        f16(18),
        u8(38),
        u8(39),
        u8(40),
        u8(41),
        f16(29),
        f16(30),
        u32(21),
        i32(22),
        u32(24),
        f16(20),
        u32(25),
        E,
        hidden,
        inter,
        moe_dim,
        num_rows,
    )
    if num_ranks > 1:
        _route_ffn_unfused_allreduce(
            ctx, f16(15), num_rows, hidden, rank_id, num_ranks
        )
    gemma4_moe_tail[
        num_cores=DRAGONFLY_NUM_CORES,
        multiply_before_cast=True,
        next_norm=next_norm,
    ](
        f16(42),
        f16(43),
        f16(15),
        f16(15).unsafe_offset(hidden),
        f16(16),
        f16(44),
        f16(45),
        f16(46),
        f16(47),
        f16(48),
        num_rows,
        hidden,
        2 * hidden,
        f32s[5],
        f32s[6],
        f32s[7],
        f32s[8],
        ctx,
    )


def _layer_execute[
    cache_is_int8: Bool,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    interleaved: Bool,
    eps_recip: Int,
    k_eq_v: Bool,
    local_window_size: Int,
    num_experts: Int,
    top_k: Int,
    inter: Int,
    eps_post_attn: Float32,
    eps_pre_ffn: Float32,
    eps_pre_expert: Float32,
    eps_gate: Float32,
    root: Float32,
    loss_scale_recip_shared: Int,
    loss_scale_recip_moe: Int,
    eps_mlp: Float32,
    eps_moe: Float32,
    eps_post_ffn: Float32,
    eps_next: Float32,
    next_norm: Bool,
    eps_in: Float32,
    pre_norm: Bool,
    rank_id: Int,
    num_ranks: Int,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    op: StaticString,
    attn_out: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    qkv_out: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    xq_out: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    heads_out: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    c: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    residual_out: TileTensor[
        mut=True, DType.float16, address_space=.generic, ...
    ],
    mlp_in: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    expert_in: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    router_idx: TileTensor[mut=True, DType.int32, address_space=.generic, ...],
    router_weight: TileTensor[
        mut=True, DType.float16, address_space=.generic, ...
    ],
    expert_start_indices: TileTensor[
        mut=True, DType.uint32, address_space=.generic, ...
    ],
    expert_ids: TileTensor[mut=True, DType.int32, address_space=.generic, ...],
    expert_usage_stats: TileTensor[
        mut=True, DType.uint32, address_space=.generic, ...
    ],
    restore_token_order: TileTensor[
        mut=True, DType.uint32, address_space=.generic, ...
    ],
    token_expert_order: TileTensor[
        mut=True, DType.uint32, address_space=.generic, ...
    ],
    expert_x: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    router_in: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    scores: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    gu_shared: TileTensor[mut=True, DType.float16, address_space=.generic, ...],
    gu_experts: TileTensor[
        mut=True, DType.float16, address_space=.generic, ...
    ],
    normed_next: TileTensor[
        mut=True, DType.float16, address_space=.generic, ...
    ],
    residual_next: TileTensor[
        mut=True, DType.float16, address_space=.generic, ...
    ],
    normed: TileTensor[DType.float16, address_space=.generic, ...],
    qkv_w: TileTensor[DType.uint16, address_space=.generic, ...],
    o_w: TileTensor[DType.uint16, address_space=.generic, ...],
    input_row_offsets: TileTensor[DType.uint32, address_space=.generic, ...],
    freqs_cis: TileTensor[DType.float16, address_space=.generic, ...],
    q_gamma: TileTensor[DType.float16, address_space=.generic, ...],
    k_gamma: TileTensor[DType.float16, address_space=.generic, ...],
    kv_blocks_p: KVCacheArg[DType.float16, deferred_kv],
    kv_page_size: Int,
    kv_heads: Int,
    kv_head_dim: Int,
    kv_num_layers: Int,
    cache_lengths: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_lookup_table: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_scales_p: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_idx: UInt32,
    scale: Float32,
    residual: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_post_attn: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_pre_ffn: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_pre_expert: TileTensor[DType.float16, address_space=.generic, ...],
    router_scale: TileTensor[DType.float16, address_space=.generic, ...],
    router_w: TileTensor[DType.float16, address_space=.generic, ...],
    per_expert_scale: TileTensor[DType.float16, address_space=.generic, ...],
    w_shared_gate_up: TileTensor[DType.uint16, address_space=.generic, ...],
    w_shared_down: TileTensor[DType.uint16, address_space=.generic, ...],
    w_gate_up: TileTensor[DType.uint16, address_space=.generic, ...],
    w_down: TileTensor[DType.uint16, address_space=.generic, ...],
    moe_dim_scalar: UInt32,
    gamma_mlp: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_moe: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_post_ffn: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_next: TileTensor[DType.float16, address_space=.generic, ...],
    layer_scalar: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_in: TileTensor[DType.float16, address_space=.generic, ...],
    ctx: DeviceContext,
) raises:
    """Shape checks, then the single launch when the layer is a decode step
    every stage fuses, else the three dispatches in order."""
    comptime assert attn_out.rank == 2
    comptime assert qkv_out.rank == 2
    comptime assert xq_out.rank == 2
    comptime assert heads_out.rank == 2
    comptime assert c.rank == 2
    comptime assert residual_out.rank == 2
    comptime assert mlp_in.rank == 2
    comptime assert expert_in.rank == 2
    comptime assert router_idx.rank == 2
    comptime assert router_weight.rank == 2
    comptime assert expert_start_indices.rank == 1
    comptime assert expert_ids.rank == 1
    comptime assert expert_usage_stats.rank == 1
    comptime assert restore_token_order.rank == 1
    comptime assert token_expert_order.rank == 1
    comptime assert expert_x.rank == 2
    comptime assert router_in.rank == 2
    comptime assert scores.rank == 2
    comptime assert gu_shared.rank == 2
    comptime assert gu_experts.rank == 2
    comptime assert normed_next.rank == 2
    comptime assert residual_next.rank == 2
    comptime assert normed.rank == 2
    comptime assert qkv_w.rank == 2
    comptime assert o_w.rank == 2
    comptime assert input_row_offsets.rank == 1
    comptime assert freqs_cis.rank == 2
    comptime assert q_gamma.rank == 1
    comptime assert k_gamma.rank == 1
    comptime assert cache_lengths.rank == 1
    comptime assert kv_lookup_table.rank == 2
    comptime assert residual.rank == 2
    comptime assert gamma_post_attn.rank == 1
    comptime assert gamma_pre_ffn.rank == 1
    comptime assert gamma_pre_expert.rank == 1
    comptime assert router_scale.rank == 1
    comptime assert router_w.rank == 2
    comptime assert per_expert_scale.rank == 1
    comptime assert w_shared_gate_up.rank == 2
    comptime assert w_shared_down.rank == 2
    comptime assert w_gate_up.rank == 3
    comptime assert w_down.rank == 3
    comptime assert gamma_mlp.rank == 1
    comptime assert gamma_moe.rank == 1
    comptime assert gamma_post_ffn.rank == 1
    comptime assert gamma_next.rank == 1
    comptime assert layer_scalar.rank == 1
    comptime assert gamma_in.rank == 1
    comptime assert (
        num_experts > 0 and top_k > 0 and inter > 0
    ), "gemma4_moe_layer: bad params"
    comptime local_window = local_window_size if local_window_size > 0 else 0
    comptime gelu_scale_s = 1.0 / Float64(loss_scale_recip_shared)
    comptime gelu_scale_e = 1.0 / Float64(loss_scale_recip_moe)
    var e = Int(normed.dim[1]())
    var num_rows = Int(normed.dim[0]())
    var hidden = e
    # The fused launch calls the router GEMV directly, which has no K tail,
    # so it needs the dispatch's own length check.
    if hidden % _VEC_W != 0:
        raise Error("gemma4_moe_layer: hidden must be a multiple of 64")
    var moe_dim = Int(moe_dim_scalar)
    var total = num_rows * top_k
    if moe_dim <= 0:
        raise Error(op, ": moe_dim must be positive")
    _check_attn_operands[
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        page_size=page_size,
        k_eq_v=k_eq_v,
    ](
        op,
        e,
        kv_page_size,
        kv_heads,
        kv_head_dim,
        Int(qkv_w.dim[0]()) * Int(qkv_w.dim[1]()) * 2,
        Int(o_w.dim[0]()) * Int(o_w.dim[1]()) * 2,
    )
    if (
        attn_out.layout.shape_coord() != normed.layout.shape_coord()
        or residual.layout.shape_coord() != normed.layout.shape_coord()
        or residual_out.layout.shape_coord() != normed.layout.shape_coord()
        or mlp_in.layout.shape_coord() != normed.layout.shape_coord()
        or expert_x.layout.shape_coord() != normed.layout.shape_coord()
        or router_in.layout.shape_coord() != normed.layout.shape_coord()
        or normed_next.layout.shape_coord() != normed.layout.shape_coord()
        or residual_next.layout.shape_coord() != normed.layout.shape_coord()
    ):
        raise Error(op, ": a [rows, hidden] tensor is off")
    if Int(c.dim[0]()) != num_rows or Int(c.dim[1]()) != 2 * hidden:
        raise Error(op, ": c must be [rows, 2 * hidden]")
    if (
        Int(expert_in.dim[0]()) != total
        or Int(expert_in.dim[1]()) != hidden
        or Int(scores.dim[0]()) != num_rows
        or Int(scores.dim[1]()) != num_experts
        or Int(router_idx.dim[0]()) != num_rows
        or Int(router_idx.dim[1]()) != top_k
        or Int(router_weight.dim[0]()) != num_rows
        or Int(router_weight.dim[1]()) != top_k
        or Int(expert_start_indices.dim[0]()) != num_experts + 1
        or Int(expert_ids.dim[0]()) != num_experts
        or Int(expert_usage_stats.dim[0]()) != 2
        or Int(restore_token_order.dim[0]()) != total
        or Int(token_expert_order.dim[0]()) != total
    ):
        raise Error(op, ": a routing tensor's shape is off")
    if (
        Int(gamma_post_attn.dim[0]()) != hidden
        or Int(gamma_pre_ffn.dim[0]()) != hidden
        or Int(gamma_pre_expert.dim[0]()) != hidden
        or Int(router_scale.dim[0]()) != hidden
        or Int(gamma_mlp.dim[0]()) != hidden
        or Int(gamma_moe.dim[0]()) != hidden
        or Int(gamma_post_ffn.dim[0]()) != hidden
        or Int(gamma_next.dim[0]()) != hidden
        or Int(gamma_in.dim[0]()) != hidden
    ):
        raise Error(op, ": every gamma must be [hidden]")
    if (
        Int(router_w.dim[0]()) != num_experts
        or Int(router_w.dim[1]()) != hidden
        or Int(per_expert_scale.dim[0]()) != num_experts
    ):
        raise Error(op, ": router_w / per_expert_scale shapes are off")
    if num_ranks > 1:
        _ar_require_pow2["gemma4_moe_layer"](num_ranks)

    var batch_size = Int(input_row_offsets.dim[0]()) - 1
    var max_pages_per_seq = Int(kv_lookup_table.dim[1]())
    check_fa_paged_table(
        op,
        batch_size,
        max_pages_per_seq,
        fa_paged_max_batch[dma_kv],
        fa_paged_max_lut_pages_per_seq[dma_kv],
    )
    var qk_norm_eps = Float32(1) / Float32(eps_recip)
    var scale_h = scale.cast[.float16]()

    var normed_p = (
        normed.as_unsafe_any_origin().unsafe_ptr().unsafe_mut_cast[True]()
    )
    comptime if pre_norm:
        normed_p = (
            normed_next.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
    var ptrs = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR](
        attn_out.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        normed_p.unsafe_bitcast[NoneType](),
        qkv_w.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        o_w.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        freqs_cis.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        input_row_offsets.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        cache_lengths.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        _kv_ptr_slot[deferred_kv](
            kv_blocks_p,
            kv_lookup_table.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
        ),
        kv_lookup_table.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        q_gamma.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        k_gamma.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        kv_scales_p.unsafe_bitcast[NoneType](),
        qkv_out.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        xq_out.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        heads_out.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        c.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        residual_out.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        mlp_in.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        expert_in.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        router_idx.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        router_weight.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        expert_start_indices.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        expert_ids.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        expert_usage_stats.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        restore_token_order.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        token_expert_order.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        expert_x.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        router_in.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        scores.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gu_shared.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gu_experts.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        residual.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_post_attn.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_pre_ffn.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_pre_expert.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        router_scale.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        router_w.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        per_expert_scale.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_shared_gate_up.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_shared_down.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_gate_up.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_down.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        normed_next.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        residual_next.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_mlp.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_moe.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_post_ffn.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_next.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        layer_scalar.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_in.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
    )
    var ints = StaticTuple[Int, 9](
        e,
        batch_size,
        kv_num_layers,
        max_pages_per_seq,
        Int(layer_idx),
        num_rows,
        hidden,
        inter,
        moe_dim,
    )
    var f32s = StaticTuple[Float32, 10](
        qk_norm_eps,
        eps_post_attn,
        eps_pre_ffn,
        eps_pre_expert,
        eps_gate,
        eps_mlp,
        eps_moe,
        eps_post_ffn,
        eps_next,
        eps_in,
    )
    var f16s = StaticTuple[Float16, 2](scale_h, Float16(root))
    var fused = _layer_fusable(
        num_rows, num_experts, top_k, hidden, inter, moe_dim
    ) and (
        not dma_kv or _fused_decode_table_fits(batch_size, max_pages_per_seq)
    )
    if fused:
        comptime if deferred_kv:
            _layer_launch_deferred[
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                interleaved=interleaved,
                k_eq_v=k_eq_v,
                cache_is_int8=cache_is_int8,
                E=num_experts,
                TOP_K=top_k,
                gelu_scale_s=gelu_scale_s,
                gelu_scale_e=gelu_scale_e,
                next_norm=next_norm,
                pre_norm=pre_norm,
                act_s=act_s,
                act_e=act_e,
            ](
                ctx,
                ptrs,
                kv_blocks_p,
                ints,
                f32s,
                f16s,
                UInt32(rank_id),
                UInt32(num_ranks),
            )
        else:
            _layer_launch[
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=page_size,
                local_window=local_window,
                interleaved=interleaved,
                k_eq_v=k_eq_v,
                cache_is_int8=cache_is_int8,
                E=num_experts,
                TOP_K=top_k,
                gelu_scale_s=gelu_scale_s,
                gelu_scale_e=gelu_scale_e,
                next_norm=next_norm,
                pre_norm=pre_norm,
                act_s=act_s,
                act_e=act_e,
                dma_kv=dma_kv,
            ](ctx, ptrs, ints, f32s, f16s, UInt32(rank_id), UInt32(num_ranks))
    else:
        _layer_unfused[
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            local_window=local_window,
            interleaved=interleaved,
            k_eq_v=k_eq_v,
            cache_is_int8=cache_is_int8,
            E=num_experts,
            TOP_K=top_k,
            loss_scale_recip_shared=loss_scale_recip_shared,
            loss_scale_recip_moe=loss_scale_recip_moe,
            next_norm=next_norm,
            pre_norm=pre_norm,
            act_s=act_s,
            act_e=act_e,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ](ctx, ptrs, ints, f32s, f16s, rank_id, num_ranks, kv_blocks_p)


@extensibility.register("moe.gemma4_moe_layer", DRAGONFLY)
struct Gemma4MoeLayer:
    """A Gemma4 MoE decoder layer as one launch, fp16 KV cache; see the
    module docstring. Operands are the attention composite's (`normed`
    through `scale`), then the route+feed-forward composite's own inputs
    (`residual` through `b_scale`), then the tail's gammas and
    `layer_scalar`. Outputs are the attention composite's four, the
    route+feed-forward composite's sixteen, then the tail's `normed_next`
    and `residual_next`. `deferred_kv` passes the cache as a `DeferredBuffer`
    the launch maps none of, so the pool is not bounded by what one launch
    can map."""

    @staticmethod
    def execute[
        n_heads: Int,
        head_dim: Int,
        n_kv_heads: Int,
        page_size: Int,
        interleaved: Bool,
        eps_recip: Int,
        k_eq_v: Bool,
        num_experts: Int,
        top_k: Int,
        inter: Int,
        eps_post_attn: Float32,
        eps_pre_ffn: Float32,
        eps_pre_expert: Float32,
        eps_gate: Float32,
        root: Float32,
        eps_mlp: Float32,
        eps_moe: Float32,
        eps_post_ffn: Float32,
        eps_next: Float32,
        next_norm: Bool,
        local_window_size: Int = -1,
        eps_in: Float32 = 1.0,
        pre_norm: Bool = False,
        loss_scale_recip_shared: Int = 1,
        loss_scale_recip_moe: Int = 1,
        rank_id: Int = 0,
        num_ranks: Int = 0,
        deferred_kv: Bool = False,
        dma_kv: Bool = False,
    ](
        attn_out: Some[Output & Tensor],
        qkv_out: Some[Output & Tensor],
        xq_out: Some[Output & Tensor],
        heads_out: Some[Output & Tensor],
        c: Some[Output & Tensor],
        residual_out: Some[Output & Tensor],
        mlp_in: Some[Output & Tensor],
        expert_in: Some[Output & Tensor],
        router_idx: Some[Output & Tensor],
        router_weight: Some[Output & Tensor],
        expert_start_indices: Some[Output & Tensor],
        expert_ids: Some[Output & Tensor],
        expert_usage_stats: Some[Output & Tensor],
        restore_token_order: Some[Output & Tensor],
        token_expert_order: Some[Output & Tensor],
        expert_x: Some[Output & Tensor],
        router_in: Some[Output & Tensor],
        scores: Some[Output & Tensor],
        gu_shared: Some[Output & Tensor],
        gu_experts: Some[Output & Tensor],
        normed_next: Some[Output & Tensor],
        residual_next: Some[Output & Tensor],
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
        residual: Some[Input & Tensor],
        gamma_post_attn: Some[Input & Tensor],
        gamma_pre_ffn: Some[Input & Tensor],
        gamma_pre_expert: Some[Input & Tensor],
        router_scale: Some[Input & Tensor],
        router_w: Some[Input & Tensor],
        per_expert_scale: Some[Input & Tensor],
        w_shared_gate_up: Some[Input & Tensor],
        w_shared_down: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        moe_dim_scalar: UInt32,
        b_scale: Some[Input & Tensor],
        gamma_mlp: Some[Input & Tensor],
        gamma_moe: Some[Input & Tensor],
        gamma_post_ffn: Some[Input & Tensor],
        gamma_next: Some[Input & Tensor],
        layer_scalar: Some[Input & Tensor],
        gamma_in: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(attn_out), TileTensorable)
        comptime assert conforms_to(type_of(qkv_out), TileTensorable)
        comptime assert conforms_to(type_of(xq_out), TileTensorable)
        comptime assert conforms_to(type_of(heads_out), TileTensorable)
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(residual_out), TileTensorable)
        comptime assert conforms_to(type_of(mlp_in), TileTensorable)
        comptime assert conforms_to(type_of(expert_in), TileTensorable)
        comptime assert conforms_to(type_of(router_idx), TileTensorable)
        comptime assert conforms_to(type_of(router_weight), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert conforms_to(type_of(expert_x), TileTensorable)
        comptime assert conforms_to(type_of(router_in), TileTensorable)
        comptime assert conforms_to(type_of(scores), TileTensorable)
        comptime assert conforms_to(type_of(gu_shared), TileTensorable)
        comptime assert conforms_to(type_of(gu_experts), TileTensorable)
        comptime assert conforms_to(type_of(normed_next), TileTensorable)
        comptime assert conforms_to(type_of(residual_next), TileTensorable)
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
        comptime assert conforms_to(type_of(residual), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_expert), TileTensorable)
        comptime assert conforms_to(type_of(router_scale), TileTensorable)
        comptime assert conforms_to(type_of(router_w), TileTensorable)
        comptime assert conforms_to(type_of(per_expert_scale), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_down), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(type_of(b_scale), TileTensorable)
        comptime assert conforms_to(type_of(gamma_mlp), TileTensorable)
        comptime assert conforms_to(type_of(gamma_moe), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_ffn), TileTensorable)
        comptime assert conforms_to(type_of(gamma_next), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar), TileTensorable)
        comptime assert conforms_to(type_of(gamma_in), TileTensorable)
        comptime assert type_of(attn_out).rank == 2
        comptime assert type_of(attn_out).dtype == DType.float16
        comptime assert type_of(qkv_out).rank == 2
        comptime assert type_of(qkv_out).dtype == DType.float16
        comptime assert type_of(xq_out).rank == 2
        comptime assert type_of(xq_out).dtype == DType.float16
        comptime assert type_of(heads_out).rank == 2
        comptime assert type_of(heads_out).dtype == DType.float16
        comptime assert type_of(c).rank == 2
        comptime assert type_of(c).dtype == DType.float16
        comptime assert type_of(residual_out).rank == 2
        comptime assert type_of(residual_out).dtype == DType.float16
        comptime assert type_of(mlp_in).rank == 2
        comptime assert type_of(mlp_in).dtype == DType.float16
        comptime assert type_of(expert_in).rank == 2
        comptime assert type_of(expert_in).dtype == DType.float16
        comptime assert type_of(router_idx).rank == 2
        comptime assert type_of(router_idx).dtype == DType.int32
        comptime assert type_of(router_weight).rank == 2
        comptime assert type_of(router_weight).dtype == DType.float16
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_start_indices).dtype == DType.uint32
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_ids).dtype == DType.int32
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(expert_usage_stats).dtype == DType.uint32
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(restore_token_order).dtype == DType.uint32
        comptime assert type_of(token_expert_order).rank == 1
        comptime assert type_of(token_expert_order).dtype == DType.uint32
        comptime assert type_of(expert_x).rank == 2
        comptime assert type_of(expert_x).dtype == DType.float16
        comptime assert type_of(router_in).rank == 2
        comptime assert type_of(router_in).dtype == DType.float16
        comptime assert type_of(scores).rank == 2
        comptime assert type_of(scores).dtype == DType.float16
        comptime assert type_of(gu_shared).rank == 2
        comptime assert type_of(gu_shared).dtype == DType.float16
        comptime assert type_of(gu_experts).rank == 2
        comptime assert type_of(gu_experts).dtype == DType.float16
        comptime assert type_of(normed_next).rank == 2
        comptime assert type_of(normed_next).dtype == DType.float16
        comptime assert type_of(residual_next).rank == 2
        comptime assert type_of(residual_next).dtype == DType.float16
        comptime assert type_of(normed).rank == 2
        comptime assert type_of(normed).dtype == DType.float16
        comptime assert type_of(qkv_w).rank == 2
        comptime assert type_of(qkv_w).dtype == DType.uint16
        comptime assert type_of(o_w).rank == 2
        comptime assert type_of(o_w).dtype == DType.uint16
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(freqs_cis).dtype == DType.float16
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(q_gamma).dtype == DType.float16
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(k_gamma).dtype == DType.float16
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(kv_blocks).dtype == DType.float16
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(residual).rank == 2
        comptime assert type_of(residual).dtype == DType.float16
        comptime assert type_of(gamma_post_attn).rank == 1
        comptime assert type_of(gamma_post_attn).dtype == DType.float16
        comptime assert type_of(gamma_pre_ffn).rank == 1
        comptime assert type_of(gamma_pre_ffn).dtype == DType.float16
        comptime assert type_of(gamma_pre_expert).rank == 1
        comptime assert type_of(gamma_pre_expert).dtype == DType.float16
        comptime assert type_of(router_scale).rank == 1
        comptime assert type_of(router_scale).dtype == DType.float16
        comptime assert type_of(router_w).rank == 2
        comptime assert type_of(router_w).dtype == DType.float16
        comptime assert type_of(per_expert_scale).rank == 1
        comptime assert type_of(per_expert_scale).dtype == DType.float16
        comptime assert type_of(w_shared_gate_up).rank == 2
        comptime assert type_of(w_shared_gate_up).dtype == DType.uint16
        comptime assert type_of(w_shared_down).rank == 2
        comptime assert type_of(w_shared_down).dtype == DType.uint16
        comptime assert type_of(w_gate_up).rank == 3
        comptime assert type_of(w_gate_up).dtype == DType.uint16
        comptime assert type_of(w_down).rank == 3
        comptime assert type_of(w_down).dtype == DType.uint16
        comptime assert type_of(b_scale).rank == 2
        comptime assert type_of(b_scale).dtype == DType.uint8
        comptime assert type_of(gamma_mlp).rank == 1
        comptime assert type_of(gamma_mlp).dtype == DType.float16
        comptime assert type_of(gamma_moe).rank == 1
        comptime assert type_of(gamma_moe).dtype == DType.float16
        comptime assert type_of(gamma_post_ffn).rank == 1
        comptime assert type_of(gamma_post_ffn).dtype == DType.float16
        comptime assert type_of(gamma_next).rank == 1
        comptime assert type_of(gamma_next).dtype == DType.float16
        comptime assert type_of(layer_scalar).rank == 1
        comptime assert type_of(layer_scalar).dtype == DType.float16
        comptime assert type_of(gamma_in).rank == 1
        comptime assert type_of(gamma_in).dtype == DType.float16
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "gemma4_moe_layer: unsupported target ",
                ctx.target.device_kind_label(),
            )
        _ = b_scale
        # The cache argument: the pool's pointer, or in deferred mode the
        # `DeferredBuffer` covering it, unmapped by the launch.
        var blocks_ptr = (
            kv_blocks.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
        )
        var kv_blocks_arg: KVCacheArg[DType.float16, deferred_kv]
        comptime if deferred_kv:
            kv_blocks_arg = deferred_kv_blocks(
                kv_blocks.to_tile_tensor[DType.float16]()
            )
        else:
            kv_blocks_arg = blocks_ptr
        # No scale operand on the fp16 path; a live buffer stands in as the
        # never-read operand: the cache in pointer mode, the lookup table in
        # deferred and DMA-KV modes, where the cache must not be a pointer
        # argument (that would map it whole, HSV32).
        var lut_ptr = (
            kv_lookup_table.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var scales_stand_in: Pointer[Float16, MutUnsafeAnyOrigin]
        comptime if deferred_kv or dma_kv:
            scales_stand_in = lut_ptr.unsafe_bitcast[Float16]()
        else:
            scales_stand_in = blocks_ptr
        _layer_execute[
            cache_is_int8=False,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            interleaved=interleaved,
            eps_recip=eps_recip,
            k_eq_v=k_eq_v,
            local_window_size=local_window_size,
            num_experts=num_experts,
            top_k=top_k,
            inter=inter,
            eps_post_attn=eps_post_attn,
            eps_pre_ffn=eps_pre_ffn,
            eps_pre_expert=eps_pre_expert,
            eps_gate=eps_gate,
            root=root,
            loss_scale_recip_shared=loss_scale_recip_shared,
            loss_scale_recip_moe=loss_scale_recip_moe,
            eps_mlp=eps_mlp,
            eps_moe=eps_moe,
            eps_post_ffn=eps_post_ffn,
            eps_next=eps_next,
            next_norm=next_norm,
            eps_in=eps_in,
            pre_norm=pre_norm,
            rank_id=rank_id,
            num_ranks=num_ranks,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ](
            "gemma4_moe_layer",
            attn_out.to_tile_tensor[DType.float16](),
            qkv_out.to_tile_tensor[DType.float16](),
            xq_out.to_tile_tensor[DType.float16](),
            heads_out.to_tile_tensor[DType.float16](),
            c.to_tile_tensor[DType.float16](),
            residual_out.to_tile_tensor[DType.float16](),
            mlp_in.to_tile_tensor[DType.float16](),
            expert_in.to_tile_tensor[DType.float16](),
            router_idx.to_tile_tensor[DType.int32](),
            router_weight.to_tile_tensor[DType.float16](),
            expert_start_indices.to_tile_tensor[DType.uint32](),
            expert_ids.to_tile_tensor[DType.int32](),
            expert_usage_stats.to_tile_tensor[DType.uint32](),
            restore_token_order.to_tile_tensor[DType.uint32](),
            token_expert_order.to_tile_tensor[DType.uint32](),
            expert_x.to_tile_tensor[DType.float16](),
            router_in.to_tile_tensor[DType.float16](),
            scores.to_tile_tensor[DType.float16](),
            gu_shared.to_tile_tensor[DType.float16](),
            gu_experts.to_tile_tensor[DType.float16](),
            normed_next.to_tile_tensor[DType.float16](),
            residual_next.to_tile_tensor[DType.float16](),
            normed.to_tile_tensor[DType.float16](),
            qkv_w.to_tile_tensor[DType.uint16](),
            o_w.to_tile_tensor[DType.uint16](),
            input_row_offsets.to_tile_tensor[DType.uint32](),
            freqs_cis.to_tile_tensor[DType.float16](),
            q_gamma.to_tile_tensor[DType.float16](),
            k_gamma.to_tile_tensor[DType.float16](),
            kv_blocks_arg,
            Int(kv_blocks.shape()[3].value()),
            Int(kv_blocks.shape()[4].value()),
            Int(kv_blocks.shape()[5].value()),
            Int(kv_blocks.shape()[2].value()),
            cache_lengths.to_tile_tensor[DType.uint32](),
            kv_lookup_table.to_tile_tensor[DType.uint32](),
            # The never-read scale stand-in, as the attention composite.
            scales_stand_in,
            layer_idx,
            scale,
            residual.to_tile_tensor[DType.float16](),
            gamma_post_attn.to_tile_tensor[DType.float16](),
            gamma_pre_ffn.to_tile_tensor[DType.float16](),
            gamma_pre_expert.to_tile_tensor[DType.float16](),
            router_scale.to_tile_tensor[DType.float16](),
            router_w.to_tile_tensor[DType.float16](),
            per_expert_scale.to_tile_tensor[DType.float16](),
            w_shared_gate_up.to_tile_tensor[DType.uint16](),
            w_shared_down.to_tile_tensor[DType.uint16](),
            w_gate_up.to_tile_tensor[DType.uint16](),
            w_down.to_tile_tensor[DType.uint16](),
            moe_dim_scalar,
            gamma_mlp.to_tile_tensor[DType.float16](),
            gamma_moe.to_tile_tensor[DType.float16](),
            gamma_post_ffn.to_tile_tensor[DType.float16](),
            gamma_next.to_tile_tensor[DType.float16](),
            layer_scalar.to_tile_tensor[DType.float16](),
            gamma_in.to_tile_tensor[DType.float16](),
            ctx,
        )


@extensibility.register("moe.gemma4_moe_layer.mxint8", DRAGONFLY)
struct Gemma4MoeLayerMxint8:
    """`moe.gemma4_moe_layer` over a per-block MXINT8 int8 KV
    cache: the same operands plus the paged `kv_scales` after
    `kv_lookup_table`, where the attention composite's `.mxint8` puts it."""

    @staticmethod
    def execute[
        n_heads: Int,
        head_dim: Int,
        n_kv_heads: Int,
        page_size: Int,
        interleaved: Bool,
        eps_recip: Int,
        k_eq_v: Bool,
        num_experts: Int,
        top_k: Int,
        inter: Int,
        eps_post_attn: Float32,
        eps_pre_ffn: Float32,
        eps_pre_expert: Float32,
        eps_gate: Float32,
        root: Float32,
        eps_mlp: Float32,
        eps_moe: Float32,
        eps_post_ffn: Float32,
        eps_next: Float32,
        next_norm: Bool,
        local_window_size: Int = -1,
        eps_in: Float32 = 1.0,
        pre_norm: Bool = False,
        loss_scale_recip_shared: Int = 1,
        loss_scale_recip_moe: Int = 1,
        rank_id: Int = 0,
        num_ranks: Int = 0,
    ](
        attn_out: Some[Output & Tensor],
        qkv_out: Some[Output & Tensor],
        xq_out: Some[Output & Tensor],
        heads_out: Some[Output & Tensor],
        c: Some[Output & Tensor],
        residual_out: Some[Output & Tensor],
        mlp_in: Some[Output & Tensor],
        expert_in: Some[Output & Tensor],
        router_idx: Some[Output & Tensor],
        router_weight: Some[Output & Tensor],
        expert_start_indices: Some[Output & Tensor],
        expert_ids: Some[Output & Tensor],
        expert_usage_stats: Some[Output & Tensor],
        restore_token_order: Some[Output & Tensor],
        token_expert_order: Some[Output & Tensor],
        expert_x: Some[Output & Tensor],
        router_in: Some[Output & Tensor],
        scores: Some[Output & Tensor],
        gu_shared: Some[Output & Tensor],
        gu_experts: Some[Output & Tensor],
        normed_next: Some[Output & Tensor],
        residual_next: Some[Output & Tensor],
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
        residual: Some[Input & Tensor],
        gamma_post_attn: Some[Input & Tensor],
        gamma_pre_ffn: Some[Input & Tensor],
        gamma_pre_expert: Some[Input & Tensor],
        router_scale: Some[Input & Tensor],
        router_w: Some[Input & Tensor],
        per_expert_scale: Some[Input & Tensor],
        w_shared_gate_up: Some[Input & Tensor],
        w_shared_down: Some[Input & Tensor],
        w_gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        moe_dim_scalar: UInt32,
        b_scale: Some[Input & Tensor],
        gamma_mlp: Some[Input & Tensor],
        gamma_moe: Some[Input & Tensor],
        gamma_post_ffn: Some[Input & Tensor],
        gamma_next: Some[Input & Tensor],
        layer_scalar: Some[Input & Tensor],
        gamma_in: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(attn_out), TileTensorable)
        comptime assert conforms_to(type_of(qkv_out), TileTensorable)
        comptime assert conforms_to(type_of(xq_out), TileTensorable)
        comptime assert conforms_to(type_of(heads_out), TileTensorable)
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(residual_out), TileTensorable)
        comptime assert conforms_to(type_of(mlp_in), TileTensorable)
        comptime assert conforms_to(type_of(expert_in), TileTensorable)
        comptime assert conforms_to(type_of(router_idx), TileTensorable)
        comptime assert conforms_to(type_of(router_weight), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert conforms_to(
            type_of(restore_token_order), TileTensorable
        )
        comptime assert conforms_to(type_of(token_expert_order), TileTensorable)
        comptime assert conforms_to(type_of(expert_x), TileTensorable)
        comptime assert conforms_to(type_of(router_in), TileTensorable)
        comptime assert conforms_to(type_of(scores), TileTensorable)
        comptime assert conforms_to(type_of(gu_shared), TileTensorable)
        comptime assert conforms_to(type_of(gu_experts), TileTensorable)
        comptime assert conforms_to(type_of(normed_next), TileTensorable)
        comptime assert conforms_to(type_of(residual_next), TileTensorable)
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
        comptime assert conforms_to(type_of(residual), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_expert), TileTensorable)
        comptime assert conforms_to(type_of(router_scale), TileTensorable)
        comptime assert conforms_to(type_of(router_w), TileTensorable)
        comptime assert conforms_to(type_of(per_expert_scale), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_down), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime assert conforms_to(type_of(b_scale), TileTensorable)
        comptime assert conforms_to(type_of(gamma_mlp), TileTensorable)
        comptime assert conforms_to(type_of(gamma_moe), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_ffn), TileTensorable)
        comptime assert conforms_to(type_of(gamma_next), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar), TileTensorable)
        comptime assert conforms_to(type_of(gamma_in), TileTensorable)
        comptime assert type_of(attn_out).rank == 2
        comptime assert type_of(attn_out).dtype == DType.float16
        comptime assert type_of(qkv_out).rank == 2
        comptime assert type_of(qkv_out).dtype == DType.float16
        comptime assert type_of(xq_out).rank == 2
        comptime assert type_of(xq_out).dtype == DType.float16
        comptime assert type_of(heads_out).rank == 2
        comptime assert type_of(heads_out).dtype == DType.float16
        comptime assert type_of(c).rank == 2
        comptime assert type_of(c).dtype == DType.float16
        comptime assert type_of(residual_out).rank == 2
        comptime assert type_of(residual_out).dtype == DType.float16
        comptime assert type_of(mlp_in).rank == 2
        comptime assert type_of(mlp_in).dtype == DType.float16
        comptime assert type_of(expert_in).rank == 2
        comptime assert type_of(expert_in).dtype == DType.float16
        comptime assert type_of(router_idx).rank == 2
        comptime assert type_of(router_idx).dtype == DType.int32
        comptime assert type_of(router_weight).rank == 2
        comptime assert type_of(router_weight).dtype == DType.float16
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_start_indices).dtype == DType.uint32
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_ids).dtype == DType.int32
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(expert_usage_stats).dtype == DType.uint32
        comptime assert type_of(restore_token_order).rank == 1
        comptime assert type_of(restore_token_order).dtype == DType.uint32
        comptime assert type_of(token_expert_order).rank == 1
        comptime assert type_of(token_expert_order).dtype == DType.uint32
        comptime assert type_of(expert_x).rank == 2
        comptime assert type_of(expert_x).dtype == DType.float16
        comptime assert type_of(router_in).rank == 2
        comptime assert type_of(router_in).dtype == DType.float16
        comptime assert type_of(scores).rank == 2
        comptime assert type_of(scores).dtype == DType.float16
        comptime assert type_of(gu_shared).rank == 2
        comptime assert type_of(gu_shared).dtype == DType.float16
        comptime assert type_of(gu_experts).rank == 2
        comptime assert type_of(gu_experts).dtype == DType.float16
        comptime assert type_of(normed_next).rank == 2
        comptime assert type_of(normed_next).dtype == DType.float16
        comptime assert type_of(residual_next).rank == 2
        comptime assert type_of(residual_next).dtype == DType.float16
        comptime assert type_of(normed).rank == 2
        comptime assert type_of(normed).dtype == DType.float16
        comptime assert type_of(qkv_w).rank == 2
        comptime assert type_of(qkv_w).dtype == DType.uint16
        comptime assert type_of(o_w).rank == 2
        comptime assert type_of(o_w).dtype == DType.uint16
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(freqs_cis).rank == 2
        comptime assert type_of(freqs_cis).dtype == DType.float16
        comptime assert type_of(q_gamma).rank == 1
        comptime assert type_of(q_gamma).dtype == DType.float16
        comptime assert type_of(k_gamma).rank == 1
        comptime assert type_of(k_gamma).dtype == DType.float16
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(kv_blocks).dtype == DType.int8
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(kv_scales).rank == 6
        comptime assert type_of(kv_scales).dtype == DType.float16
        comptime assert type_of(residual).rank == 2
        comptime assert type_of(residual).dtype == DType.float16
        comptime assert type_of(gamma_post_attn).rank == 1
        comptime assert type_of(gamma_post_attn).dtype == DType.float16
        comptime assert type_of(gamma_pre_ffn).rank == 1
        comptime assert type_of(gamma_pre_ffn).dtype == DType.float16
        comptime assert type_of(gamma_pre_expert).rank == 1
        comptime assert type_of(gamma_pre_expert).dtype == DType.float16
        comptime assert type_of(router_scale).rank == 1
        comptime assert type_of(router_scale).dtype == DType.float16
        comptime assert type_of(router_w).rank == 2
        comptime assert type_of(router_w).dtype == DType.float16
        comptime assert type_of(per_expert_scale).rank == 1
        comptime assert type_of(per_expert_scale).dtype == DType.float16
        comptime assert type_of(w_shared_gate_up).rank == 2
        comptime assert type_of(w_shared_gate_up).dtype == DType.uint16
        comptime assert type_of(w_shared_down).rank == 2
        comptime assert type_of(w_shared_down).dtype == DType.uint16
        comptime assert type_of(w_gate_up).rank == 3
        comptime assert type_of(w_gate_up).dtype == DType.uint16
        comptime assert type_of(w_down).rank == 3
        comptime assert type_of(w_down).dtype == DType.uint16
        comptime assert type_of(b_scale).rank == 2
        comptime assert type_of(b_scale).dtype == DType.uint8
        comptime assert type_of(gamma_mlp).rank == 1
        comptime assert type_of(gamma_mlp).dtype == DType.float16
        comptime assert type_of(gamma_moe).rank == 1
        comptime assert type_of(gamma_moe).dtype == DType.float16
        comptime assert type_of(gamma_post_ffn).rank == 1
        comptime assert type_of(gamma_post_ffn).dtype == DType.float16
        comptime assert type_of(gamma_next).rank == 1
        comptime assert type_of(gamma_next).dtype == DType.float16
        comptime assert type_of(layer_scalar).rank == 1
        comptime assert type_of(layer_scalar).dtype == DType.float16
        comptime assert type_of(gamma_in).rank == 1
        comptime assert type_of(gamma_in).dtype == DType.float16
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "gemma4_moe_layer.mxint8: unsupported target ",
                ctx.target.device_kind_label(),
            )
        _ = b_scale
        _layer_execute[
            cache_is_int8=True,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=page_size,
            interleaved=interleaved,
            eps_recip=eps_recip,
            k_eq_v=k_eq_v,
            local_window_size=local_window_size,
            num_experts=num_experts,
            top_k=top_k,
            inter=inter,
            eps_post_attn=eps_post_attn,
            eps_pre_ffn=eps_pre_ffn,
            eps_pre_expert=eps_pre_expert,
            eps_gate=eps_gate,
            root=root,
            loss_scale_recip_shared=loss_scale_recip_shared,
            loss_scale_recip_moe=loss_scale_recip_moe,
            eps_mlp=eps_mlp,
            eps_moe=eps_moe,
            eps_post_ffn=eps_post_ffn,
            eps_next=eps_next,
            next_norm=next_norm,
            eps_in=eps_in,
            pre_norm=pre_norm,
            rank_id=rank_id,
            num_ranks=num_ranks,
        ](
            "gemma4_moe_layer.mxint8",
            attn_out.to_tile_tensor[DType.float16](),
            qkv_out.to_tile_tensor[DType.float16](),
            xq_out.to_tile_tensor[DType.float16](),
            heads_out.to_tile_tensor[DType.float16](),
            c.to_tile_tensor[DType.float16](),
            residual_out.to_tile_tensor[DType.float16](),
            mlp_in.to_tile_tensor[DType.float16](),
            expert_in.to_tile_tensor[DType.float16](),
            router_idx.to_tile_tensor[DType.int32](),
            router_weight.to_tile_tensor[DType.float16](),
            expert_start_indices.to_tile_tensor[DType.uint32](),
            expert_ids.to_tile_tensor[DType.int32](),
            expert_usage_stats.to_tile_tensor[DType.uint32](),
            restore_token_order.to_tile_tensor[DType.uint32](),
            token_expert_order.to_tile_tensor[DType.uint32](),
            expert_x.to_tile_tensor[DType.float16](),
            router_in.to_tile_tensor[DType.float16](),
            scores.to_tile_tensor[DType.float16](),
            gu_shared.to_tile_tensor[DType.float16](),
            gu_experts.to_tile_tensor[DType.float16](),
            normed_next.to_tile_tensor[DType.float16](),
            residual_next.to_tile_tensor[DType.float16](),
            normed.to_tile_tensor[DType.float16](),
            qkv_w.to_tile_tensor[DType.uint16](),
            o_w.to_tile_tensor[DType.uint16](),
            input_row_offsets.to_tile_tensor[DType.uint32](),
            freqs_cis.to_tile_tensor[DType.float16](),
            q_gamma.to_tile_tensor[DType.float16](),
            k_gamma.to_tile_tensor[DType.float16](),
            kv_blocks.to_tile_tensor[DType.int8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[.float16]](),
            Int(kv_blocks.shape()[3].value()),
            Int(kv_blocks.shape()[4].value()),
            Int(kv_blocks.shape()[5].value()),
            Int(kv_blocks.shape()[2].value()),
            cache_lengths.to_tile_tensor[DType.uint32](),
            kv_lookup_table.to_tile_tensor[DType.uint32](),
            kv_scales.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            layer_idx,
            scale,
            residual.to_tile_tensor[DType.float16](),
            gamma_post_attn.to_tile_tensor[DType.float16](),
            gamma_pre_ffn.to_tile_tensor[DType.float16](),
            gamma_pre_expert.to_tile_tensor[DType.float16](),
            router_scale.to_tile_tensor[DType.float16](),
            router_w.to_tile_tensor[DType.float16](),
            per_expert_scale.to_tile_tensor[DType.float16](),
            w_shared_gate_up.to_tile_tensor[DType.uint16](),
            w_shared_down.to_tile_tensor[DType.uint16](),
            w_gate_up.to_tile_tensor[DType.uint16](),
            w_down.to_tile_tensor[DType.uint16](),
            moe_dim_scalar,
            gamma_mlp.to_tile_tensor[DType.float16](),
            gamma_moe.to_tile_tensor[DType.float16](),
            gamma_post_ffn.to_tile_tensor[DType.float16](),
            gamma_next.to_tile_tensor[DType.float16](),
            layer_scalar.to_tile_tensor[DType.float16](),
            gamma_in.to_tile_tensor[DType.float16](),
            ctx,
        )
