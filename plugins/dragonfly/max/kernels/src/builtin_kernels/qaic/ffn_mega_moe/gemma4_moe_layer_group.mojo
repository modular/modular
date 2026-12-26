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
"""`moe.gemma4_moe_layer_group[.mxint8]`: three consecutive
Gemma4 MoE decoder layers as one launch.

A decode step's launches each cost control time and a wait for the slower
rank, so the step runs its layers three to a launch rather than one
(`gemma4_moe_layer`). The kernel runs `_layer_body` once per layer, each
call unrolled at compile time: the bodies in a runtime loop hang in their
collectives. The layers share one set of scratch outputs, and each reads
the `normed_next` and `residual_next` the previous layer's tail wrote.
Bit `j` of `kinds` makes layer `j` a global layer rather than a sliding
one, which takes that kind's cache, RoPE table and attention geometry. A
one-row decode step `_layer_fusable` takes runs the one-row bodies; a
multi-row decode step runs the multi-row ones, with the HMX feed-forward
(`_layer_rows_mega_fusable`) from `_layer_rows_mega_min` rows or where the
GEMV one (`_layer_rows_fusable`) does not fit. Any other step runs the
three layers' unfused paths one after another.
"""

from max.gpu.host import DeviceContext, Dim

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable
from layout import TileTensor

from qaic_max.host.qaic import (
    _enqueue_function_non_device_passable,
    QAicBufferDescriptor,
    QAicJitScalarArg,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    qaic_get_jit_buffer,
)
from qaic_max.target import NPU_ALL_THREADS

from qaic_max.mapping import DeferredBuffer
from qaic_max.dma import DMAPointer, DMAPointerSource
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
)
from ..gemma4_moe_route import _VEC_W
from ..qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _ar_require_pow2,
    _qshmem_allreduce_state_for_rank,
)
from ..tile.batch_crouton import BATCH_CROUTON_ROWS
from .ffn_activation import ffn_act_type, ffn_gelu_tanh
from .gemma4_moe_layer import (
    _LAYER_CORES,
    _NPTR,
    _enqueue_layer_kernel,
    _kv_ptr_slot,
    _layer_body,
    _layer_fusable,
    _layer_rows_fusable,
    _layer_rows_mega_fusable,
    _layer_rows_mega_min,
    _layer_rows_ranks_ok,
    _layer_unfused,
)
from ..kv_cache.deferred import KVCacheArg, deferred_kv_blocks

comptime _LAYER_GROUP: Int = 3
"""Layers one group launch runs."""
comptime _SHARED_PTRS = StaticTuple[Int, 25](
    0,
    1,
    5,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    42,
    43,
    49,
)
"""The layer kernel's pointer arguments every layer of a group shares, as
indices into its signature: scratch outputs, the chain's inputs and
outputs, the row offsets and layer 0's input gamma."""
comptime _KIND_PTRS = StaticTuple[Int, 5](4, 6, 7, 8, 11)
"""The pointer arguments a layer takes from its kind: RoPE table, cache
lengths, cache, page table, cache scales."""
comptime _LAYER_PTRS = StaticTuple[Int, 20](
    2, 3, 9, 10, 19, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 44, 45, 46, 47, 48
)
"""The pointer arguments each layer has its own of: weights, gammas and its
routing output."""
comptime _GPTR: Int = 25 + 2 * 5 + _LAYER_GROUP * 20 + 1
"""Pointer arguments of `gemma4_moe_layer_group_kernel`."""
comptime _GSCALAR: Int = 26
"""Its scalar arguments: 13 ints, 10 f32s, 3 f16s."""
comptime _GARGS: Int = _GPTR + _GSCALAR + 3
"""All its arguments, the three symmetric regions last."""


@inline(.never)
def gemma4_moe_layer_group_kernel[
    num_cores: Int,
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
    cache_is_int8: Bool,
    E: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    next_norm: Bool,
    pre_norm: Bool,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
    multi_row: Bool = False,
    mega_ffn: Bool = False,
    deferred_kv: Bool = False,
    dma_kv: Bool = False,
](
    attn_out: Pointer[Float16, MutUnsafeAnyOrigin],
    normed: DMAPointer[Float16, .jit_ptr],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    qkv: Pointer[Float16, MutUnsafeAnyOrigin],
    xq: Pointer[Float16, MutUnsafeAnyOrigin],
    heads: Pointer[Float16, MutUnsafeAnyOrigin],
    c: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_out: Pointer[Float16, MutUnsafeAnyOrigin],
    mlp_in: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_in: Pointer[Float16, MutUnsafeAnyOrigin],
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
    normed_next: Pointer[Float16, MutUnsafeAnyOrigin],
    residual_next: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_in: DMAPointer[Float16, .jit_ptr],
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
    qkv_w0: DMAPointer[UInt8, .jit_ptr],
    o_w0: DMAPointer[UInt8, .jit_ptr],
    q_gamma0: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma0: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx0: Pointer[Int32, MutUnsafeAnyOrigin],
    gamma_post0: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn0: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp0: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale0: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w0: DMAPointer[Float16, .jit_ptr],
    per_expert_scale0: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu0: DMAPointer[UInt8, .jit_ptr],
    W_sdn0: DMAPointer[UInt8, .jit_ptr],
    W_egu0: DMAPointer[UInt8, .jit_ptr],
    W_edn0: DMAPointer[UInt8, .jit_ptr],
    gamma_mlp0: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_moe0: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post_ffn0: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_next0: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar0: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w1: DMAPointer[UInt8, .jit_ptr],
    o_w1: DMAPointer[UInt8, .jit_ptr],
    q_gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma1: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx1: Pointer[Int32, MutUnsafeAnyOrigin],
    gamma_post1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp1: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale1: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w1: DMAPointer[Float16, .jit_ptr],
    per_expert_scale1: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu1: DMAPointer[UInt8, .jit_ptr],
    W_sdn1: DMAPointer[UInt8, .jit_ptr],
    W_egu1: DMAPointer[UInt8, .jit_ptr],
    W_edn1: DMAPointer[UInt8, .jit_ptr],
    gamma_mlp1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_moe1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post_ffn1: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_next1: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar1: Pointer[Float16, MutUnsafeAnyOrigin],
    qkv_w2: DMAPointer[UInt8, .jit_ptr],
    o_w2: DMAPointer[UInt8, .jit_ptr],
    q_gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    k_gamma2: Pointer[Float16, MutUnsafeAnyOrigin],
    router_idx2: Pointer[Int32, MutUnsafeAnyOrigin],
    gamma_post2: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_ffn2: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_exp2: Pointer[Float16, MutUnsafeAnyOrigin],
    router_scale2: Pointer[Float16, MutUnsafeAnyOrigin],
    router_w2: DMAPointer[Float16, .jit_ptr],
    per_expert_scale2: Pointer[Float16, MutUnsafeAnyOrigin],
    W_sgu2: DMAPointer[UInt8, .jit_ptr],
    W_sdn2: DMAPointer[UInt8, .jit_ptr],
    W_egu2: DMAPointer[UInt8, .jit_ptr],
    W_edn2: DMAPointer[UInt8, .jit_ptr],
    gamma_mlp2: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_moe2: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_post_ffn2: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_next2: Pointer[Float16, MutUnsafeAnyOrigin],
    layer_scalar2: Pointer[Float16, MutUnsafeAnyOrigin],
    attn_ws: Pointer[Float16, MutUnsafeAnyOrigin],
    batch_size: Int,
    num_rows: Int,
    hidden: Int,
    inter: Int,
    moe_dim: Int,
    n_ranks: Int,
    num_layers_l: Int,
    max_pages_l: Int,
    num_layers_g: Int,
    max_pages_g: Int,
    layer_idx0: Int,
    layer_idx1: Int,
    layer_idx2: Int,
    qk_norm_eps: Float32,
    eps_post: Float32,
    eps_ffn: Float32,
    eps_exp: Float32,
    eps_gate: Float32,
    eps_mlp: Float32,
    eps_moe: Float32,
    eps_post_ffn: Float32,
    eps_next: Float32,
    eps_in: Float32,
    scale_l: Float16,
    scale_g: Float16,
    root: Float16,
    data: Pointer[UInt8, MutUnsafeAnyOrigin],
    tcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    signals: Pointer[UInt32, MutUnsafeAnyOrigin],
):
    """Device entry point: the group's layers in order, each a
    `_layer_body`. Arguments are the layer kernel's, split into the shared
    ones, the sliding (`_l`) and global (`_g`) kinds' ones, and each
    layer's own (suffix `j`). The buffers only DMA reads or writes are
    `DMAPointer`s, which the launch maps as HSV39 where the part supports
    it. `multi_row` runs each layer as `_layer_body[multi_row=True]`, for 2
    to 8 decode rows, without the cross-layer qkv prefetch; with `mega_ffn`
    too, for up to 32 rows, the feed-forward is the HMX shared MLP and the
    HMX expert kernel."""
    var qkv_w_ = StaticTuple[DMAPointer[UInt8, .jit_ptr], _LAYER_GROUP](
        qkv_w0, qkv_w1, qkv_w2
    )
    var o_w_ = StaticTuple[DMAPointer[UInt8, .jit_ptr], _LAYER_GROUP](
        o_w0, o_w1, o_w2
    )
    var q_gamma_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](q_gamma0, q_gamma1, q_gamma2)
    var k_gamma_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](k_gamma0, k_gamma1, k_gamma2)
    var router_idx_ = StaticTuple[
        Pointer[Int32, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](router_idx0, router_idx1, router_idx2)
    var gamma_post_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](gamma_post0, gamma_post1, gamma_post2)
    var gamma_ffn_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](gamma_ffn0, gamma_ffn1, gamma_ffn2)
    var gamma_exp_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](gamma_exp0, gamma_exp1, gamma_exp2)
    var router_scale_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](router_scale0, router_scale1, router_scale2)
    var router_w_ = StaticTuple[DMAPointer[Float16, .jit_ptr], _LAYER_GROUP](
        router_w0, router_w1, router_w2
    )
    var per_expert_scale_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](per_expert_scale0, per_expert_scale1, per_expert_scale2)
    var W_sgu_ = StaticTuple[DMAPointer[UInt8, .jit_ptr], _LAYER_GROUP](
        W_sgu0, W_sgu1, W_sgu2
    )
    var W_sdn_ = StaticTuple[DMAPointer[UInt8, .jit_ptr], _LAYER_GROUP](
        W_sdn0, W_sdn1, W_sdn2
    )
    var W_egu_ = StaticTuple[DMAPointer[UInt8, .jit_ptr], _LAYER_GROUP](
        W_egu0, W_egu1, W_egu2
    )
    var W_edn_ = StaticTuple[DMAPointer[UInt8, .jit_ptr], _LAYER_GROUP](
        W_edn0, W_edn1, W_edn2
    )
    var gamma_mlp_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](gamma_mlp0, gamma_mlp1, gamma_mlp2)
    var gamma_moe_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](gamma_moe0, gamma_moe1, gamma_moe2)
    var gamma_post_ffn_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](gamma_post_ffn0, gamma_post_ffn1, gamma_post_ffn2)
    var gamma_next_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](gamma_next0, gamma_next1, gamma_next2)
    var layer_scalar_ = StaticTuple[
        Pointer[Float16, MutUnsafeAnyOrigin], _LAYER_GROUP
    ](layer_scalar0, layer_scalar1, layer_scalar2)
    var layer_idx_ = StaticTuple[Int, _LAYER_GROUP](
        layer_idx0, layer_idx1, layer_idx2
    )
    comptime local_qkv = local_n_heads * local_head_dim + (
        local_n_kv_heads * local_head_dim * (1 if local_k_eq_v else 2)
    )
    comptime global_qkv = global_n_heads * global_head_dim + (
        global_n_kv_heads * global_head_dim * (1 if global_k_eq_v else 2)
    )
    # Each layer but the first streams in the first round of its qkv
    # weights during the previous layer's collective and tail.
    var qkv_first = INVALID_UDMA_HANDLE
    comptime for j in range(_LAYER_GROUP):
        comptime glob = ((kinds >> j) & 1) == 1
        comptime has_next = j < _LAYER_GROUP - 1
        comptime next_glob = ((kinds >> (j + 1)) & 1) == 1
        # Layer 0 reads the group's input; the others read what the previous
        # layer's tail wrote, which the core writes.
        comptime InSource = (
            DMAPointerSource.jit_ptr if j == 0 else DMAPointerSource.pointer
        )
        var layer_in: DMAPointer[Float16, InSource]
        comptime if j == 0:
            layer_in = rebind[DMAPointer[Float16, InSource]](normed)
        else:
            layer_in = rebind[DMAPointer[Float16, InSource]](
                DMAPointer(normed_next)
            )
        qkv_first = _layer_body[
            num_cores=num_cores,
            n_heads=global_n_heads if glob else local_n_heads,
            head_dim=global_head_dim if glob else local_head_dim,
            n_kv_heads=global_n_kv_heads if glob else local_n_kv_heads,
            page_size=page_size,
            local_window=global_window if glob else local_window,
            interleaved=global_interleaved if glob else local_interleaved,
            k_eq_v=global_k_eq_v if glob else local_k_eq_v,
            cache_is_int8=cache_is_int8,
            E=E,
            TOP_K=TOP_K,
            gelu_scale_s=gelu_scale_s,
            gelu_scale_e=gelu_scale_e,
            next_norm=next_norm or j < _LAYER_GROUP - 1,
            pre_norm=pre_norm and j == 0,
            last=j == _LAYER_GROUP - 1,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
            entry_round=deferred_kv,
            early_qkv=j > 0 and not multi_row,
            next_qkv_n=(
                (global_qkv if next_glob else local_qkv) if (
                    has_next and not multi_row
                ) else 0
            ),
            act_s=act_s,
            act_e=act_e,
            multi_row=multi_row,
            mega_ffn=mega_ffn,
        ](
            attn_out,
            layer_in,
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
            c,
            residual_out,
            mlp_in,
            expert_in,
            router_idx_[j],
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
            residual if j == 0 else residual_next,
            gamma_post_[j],
            gamma_ffn_[j],
            gamma_exp_[j],
            router_scale_[j],
            router_w_[j],
            per_expert_scale_[j],
            W_sgu_[j],
            W_sdn_[j],
            W_egu_[j],
            W_edn_[j],
            normed_next,
            residual_next,
            gamma_mlp_[j],
            gamma_moe_[j],
            gamma_post_ffn_[j],
            gamma_next_[j],
            layer_scalar_[j],
            gamma_in,
            hidden,
            batch_size,
            num_layers_g if glob else num_layers_l,
            max_pages_g if glob else max_pages_l,
            layer_idx_[j],
            qk_norm_eps,
            scale_g if glob else scale_l,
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
            qkv_w_[j + 1 if has_next else j],
            attn_ws,
            qkv_first,
        )


def _layer_group_launch[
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
    cache_is_int8: Bool,
    E: Int,
    TOP_K: Int,
    gelu_scale_s: Float64,
    gelu_scale_e: Float64,
    next_norm: Bool,
    pre_norm: Bool,
    act_s: ffn_act_type = ffn_gelu_tanh,
    act_e: ffn_act_type = ffn_gelu_tanh,
    multi_row: Bool = False,
    mega_ffn: Bool = False,
    dma_kv: Bool = False,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[
        StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR], _LAYER_GROUP
    ],
    ints: StaticTuple[StaticTuple[Int, 9], _LAYER_GROUP],
    f32s: StaticTuple[StaticTuple[Float32, 10], _LAYER_GROUP],
    f16s: StaticTuple[StaticTuple[Float16, 2], _LAYER_GROUP],
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    """One launch of `gemma4_moe_layer_group_kernel` from each layer's
    `_layer_launch` arguments. A kind no layer of the group has takes the
    other kind's pointers: the kernel never reads them, and identical
    mappings count once against the launch's mapping budget."""
    comptime assert _GARGS <= 128, "a launch carries at most 128 arguments"
    comptime kernel = gemma4_moe_layer_group_kernel[
        num_cores=_LAYER_CORES,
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
        cache_is_int8=cache_is_int8,
        E=E,
        TOP_K=TOP_K,
        gelu_scale_s=gelu_scale_s,
        gelu_scale_e=gelu_scale_e,
        next_norm=next_norm,
        pre_norm=pre_norm,
        act_s=act_s,
        act_e=act_e,
        multi_row=multi_row,
        mega_ffn=mega_ffn,
        dma_kv=dma_kv,
    ]
    var l_slot = -1
    var g_slot = -1
    for j in range(_LAYER_GROUP):
        if ((kinds >> j) & 1) == 1:
            if g_slot < 0:
                g_slot = j
        elif l_slot < 0:
            l_slot = j
    if l_slot < 0:
        l_slot = g_slot
    if g_slot < 0:
        g_slot = l_slot

    var ptr_h = List(length=_GPTR, fill=ptrs[0][_SHARED_PTRS[0]])
    var n = 0
    comptime for k in range(25):
        ptr_h[n] = ptrs[0][_SHARED_PTRS[k]]
        n += 1
    comptime for k in range(5):
        ptr_h[n] = ptrs[l_slot][_KIND_PTRS[k]]
        n += 1
    comptime for k in range(5):
        ptr_h[n] = ptrs[g_slot][_KIND_PTRS[k]]
        n += 1
    comptime for j in range(_LAYER_GROUP):
        comptime for k in range(20):
            ptr_h[n] = ptrs[j][_LAYER_PTRS[k]]
            n += 1

    # `_layer_launch`'s `ints` are (e, batch_size, num_layers,
    # max_pages_per_seq, layer_idx, num_rows, hidden, inter, moe_dim).
    var ints_h = List[Int](length=13, fill=0)
    ints_h[0] = ints[0][1]
    ints_h[1] = ints[0][5]
    ints_h[2] = ints[0][6]
    ints_h[3] = ints[0][7]
    ints_h[4] = ints[0][8]
    ints_h[5] = Int(n_ranks)
    ints_h[6] = ints[l_slot][2]
    ints_h[7] = ints[l_slot][3]
    ints_h[8] = ints[g_slot][2]
    ints_h[9] = ints[g_slot][3]
    for j in range(_LAYER_GROUP):
        ints_h[10 + j] = ints[j][4]
    var f32_h = List[Float32](length=10, fill=0)
    for i in range(10):
        f32_h[i] = f32s[0][i]
    var f16_h: List[Float16] = [
        f16s[l_slot][0],
        f16s[g_slot][0],
        f16s[0][1],
    ]

    var scalars = List(length=_GARGS, fill=QAicJitScalarArg(0, 0))
    for i in range(13):
        scalars[_GPTR + i] = QAicJitScalarArg(
            UInt64(Int(ints_h.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )
    for i in range(10):
        scalars[_GPTR + 13 + i] = QAicJitScalarArg(
            UInt64(Int(f32_h.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Float32]()),
        )
    for i in range(3):
        scalars[_GPTR + 23 + i] = QAicJitScalarArg(
            UInt64(Int(f16_h.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Float16]()),
        )
    comptime if multi_row:
        # The multi-row attention's Crouton workspace. The one-row bodies
        # never read its slot, which keeps the shared stand-in.
        comptime q_dim = max(
            local_n_heads * local_head_dim, global_n_heads * global_head_dim
        )
        comptime combined = max(
            local_n_heads * local_head_dim
            + (1 if local_k_eq_v else 2) * local_n_kv_heads * local_head_dim,
            global_n_heads * global_head_dim
            + (1 if global_k_eq_v else 2) * global_n_kv_heads * global_head_dim,
        )
        var e = ints[0][0]
        # `mega_ffn` puts the experts' combine partials, `num_rows * TOP_K`
        # rows of `hidden`, ahead of the attention's tiles.
        var partials = ints[0][5] * TOP_K * ints[0][6] if mega_ffn else 0
        var tiles = 2 * max(e, q_dim) + max(e, combined)
        comptime if mega_ffn:
            # The shared MLP's Crouton tiles share the attention's span.
            var hidden = ints[0][6]
            var leg = (ints[0][7] + 31) // 32 * 32
            tiles = max(tiles, max(hidden, leg) + max(2 * leg, hidden) + hidden)
        var attn_ws = ctx.enqueue_create_buffer[.float16](
            partials + BATCH_CROUTON_ROWS * tiles
        )
        ptr_h[_GPTR - 1] = (
            attn_ws.unsafe_ptr()
            .unsafe_bitcast[NoneType]()
            .as_unsafe_any_origin()
        )
        _enqueue_layer_kernel[kernel](
            ctx, ptr_h.unsafe_ptr(), _GPTR, scalars, _GARGS, rank, n_ranks
        )
        _ = attn_ws^
    else:
        _enqueue_layer_kernel[kernel](
            ctx, ptr_h.unsafe_ptr(), _GPTR, scalars, _GARGS, rank, n_ranks
        )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = ints_h^
    _ = f32_h^
    _ = f16_h^


def _layer_group_launch_deferred[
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
    ptrs: StaticTuple[
        StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR], _LAYER_GROUP
    ],
    kv_deferred_l: DeferredBuffer[DType.float16],
    kv_deferred_g: DeferredBuffer[DType.float16],
    ints: StaticTuple[StaticTuple[Int, 9], _LAYER_GROUP],
    f32s: StaticTuple[StaticTuple[Float32, 10], _LAYER_GROUP],
    f16s: StaticTuple[StaticTuple[Float16, 2], _LAYER_GROUP],
    rank: UInt32,
    n_ranks: UInt32,
) raises:
    """One launch of `gemma4_moe_layer_group_kernel` over deferred-mapped
    caches: like `_layer_launch_deferred`, the typed dispatch carries the
    `DeferredBuffer`s and the three symmetric regions ride as per-core
    descriptor lists."""
    comptime assert (
        not cache_is_int8
    ), "gemma4_moe_layer_group deferred: fp16 KV only"
    comptime kernel = gemma4_moe_layer_group_kernel[
        num_cores=_LAYER_CORES,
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
    var l_slot = -1
    var g_slot = -1
    for j in range(_LAYER_GROUP):
        if ((kinds >> j) & 1) == 1:
            if g_slot < 0:
                g_slot = j
        elif l_slot < 0:
            l_slot = j
    if l_slot < 0:
        l_slot = g_slot
    if g_slot < 0:
        g_slot = l_slot

    var ptr_h = List(length=_GPTR, fill=ptrs[0][_SHARED_PTRS[0]])
    var n = 0
    comptime for k in range(25):
        ptr_h[n] = ptrs[0][_SHARED_PTRS[k]]
        n += 1
    comptime for k in range(5):
        ptr_h[n] = ptrs[l_slot][_KIND_PTRS[k]]
        n += 1
    comptime for k in range(5):
        ptr_h[n] = ptrs[g_slot][_KIND_PTRS[k]]
        n += 1
    comptime for j in range(_LAYER_GROUP):
        comptime for k in range(20):
            ptr_h[n] = ptrs[j][_LAYER_PTRS[k]]
            n += 1

    # `_layer_launch`'s `ints` are (e, batch_size, num_layers,
    # max_pages_per_seq, layer_idx, num_rows, hidden, inter, moe_dim).
    var ints_h = List[Int](length=13, fill=0)
    ints_h[0] = ints[0][1]
    ints_h[1] = ints[0][5]
    ints_h[2] = ints[0][6]
    ints_h[3] = ints[0][7]
    ints_h[4] = ints[0][8]
    ints_h[5] = Int(n_ranks)
    ints_h[6] = ints[l_slot][2]
    ints_h[7] = ints[l_slot][3]
    ints_h[8] = ints[g_slot][2]
    ints_h[9] = ints[g_slot][3]
    for j in range(_LAYER_GROUP):
        ints_h[10 + j] = ints[j][4]
    var f32_h = List[Float32](length=10, fill=0)
    for i in range(10):
        f32_h[i] = f32s[0][i]
    var f16_h: List[Float16] = [
        f16s[l_slot][0],
        f16s[g_slot][0],
        f16s[0][1],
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
        # No ranks: never read; `ptr_h[2]` stands in, mapped as its own
        # tensor as `_enqueue_layer_kernel`'s no-ranks branch has it.
        var stand_in = _tensor_desc(ctx, ptr_h[2])
        data_descs = List(length=_LAYER_CORES, fill=stand_in)
        tcm_descs = List(length=_LAYER_CORES, fill=stand_in)
        sig_descs = List(length=_LAYER_CORES, fill=stand_in)
    _enqueue_function_non_device_passable(
        ctx,
        compiled,
        ptr_h[0].unsafe_bitcast[Float16](),  # attn_out
        ptr_h[1].unsafe_bitcast[Float16](),  # normed
        ptr_h[2].unsafe_bitcast[UInt32](),  # row_offsets
        ptr_h[3].unsafe_bitcast[Float16](),  # qkv
        ptr_h[4].unsafe_bitcast[Float16](),  # xq
        ptr_h[5].unsafe_bitcast[Float16](),  # heads
        ptr_h[6].unsafe_bitcast[Float16](),  # c
        ptr_h[7].unsafe_bitcast[Float16](),  # residual_out
        ptr_h[8].unsafe_bitcast[Float16](),  # mlp_in
        ptr_h[9].unsafe_bitcast[Float16](),  # expert_in
        ptr_h[10].unsafe_bitcast[Float16](),  # router_weight
        ptr_h[11].unsafe_bitcast[UInt32](),  # expert_start_indices
        ptr_h[12].unsafe_bitcast[Int32](),  # expert_ids
        ptr_h[13].unsafe_bitcast[UInt32](),  # expert_usage_stats
        ptr_h[14].unsafe_bitcast[UInt32](),  # restore_token_order
        ptr_h[15].unsafe_bitcast[UInt32](),  # token_expert_order
        ptr_h[16].unsafe_bitcast[Float16](),  # expert_x
        ptr_h[17].unsafe_bitcast[Float16](),  # router_in
        ptr_h[18].unsafe_bitcast[Float16](),  # scores
        ptr_h[19].unsafe_bitcast[Float16](),  # gu_s
        ptr_h[20].unsafe_bitcast[Float16](),  # gu_e
        ptr_h[21].unsafe_bitcast[Float16](),  # residual
        ptr_h[22].unsafe_bitcast[Float16](),  # normed_next
        ptr_h[23].unsafe_bitcast[Float16](),  # residual_next
        ptr_h[24].unsafe_bitcast[Float16](),  # gamma_in
        ptr_h[25].unsafe_bitcast[Float16](),  # freqs_l
        ptr_h[26].unsafe_bitcast[UInt32](),  # cache_lengths_l
        kv_deferred_l,  # kv_blocks_l, unmapped
        ptr_h[28].unsafe_bitcast[UInt32](),  # lookup_table_l
        ptr_h[29].unsafe_bitcast[Float16](),  # kv_scales_l
        ptr_h[30].unsafe_bitcast[Float16](),  # freqs_g
        ptr_h[31].unsafe_bitcast[UInt32](),  # cache_lengths_g
        kv_deferred_g,  # kv_blocks_g, unmapped
        ptr_h[33].unsafe_bitcast[UInt32](),  # lookup_table_g
        ptr_h[34].unsafe_bitcast[Float16](),  # kv_scales_g
        ptr_h[35].unsafe_bitcast[UInt8](),  # qkv_w0
        ptr_h[36].unsafe_bitcast[UInt8](),  # o_w0
        ptr_h[37].unsafe_bitcast[Float16](),  # q_gamma0
        ptr_h[38].unsafe_bitcast[Float16](),  # k_gamma0
        ptr_h[39].unsafe_bitcast[Int32](),  # router_idx0
        ptr_h[40].unsafe_bitcast[Float16](),  # gamma_post0
        ptr_h[41].unsafe_bitcast[Float16](),  # gamma_ffn0
        ptr_h[42].unsafe_bitcast[Float16](),  # gamma_exp0
        ptr_h[43].unsafe_bitcast[Float16](),  # router_scale0
        ptr_h[44].unsafe_bitcast[Float16](),  # router_w0
        ptr_h[45].unsafe_bitcast[Float16](),  # per_expert_scale0
        ptr_h[46].unsafe_bitcast[UInt8](),  # W_sgu0
        ptr_h[47].unsafe_bitcast[UInt8](),  # W_sdn0
        ptr_h[48].unsafe_bitcast[UInt8](),  # W_egu0
        ptr_h[49].unsafe_bitcast[UInt8](),  # W_edn0
        ptr_h[50].unsafe_bitcast[Float16](),  # gamma_mlp0
        ptr_h[51].unsafe_bitcast[Float16](),  # gamma_moe0
        ptr_h[52].unsafe_bitcast[Float16](),  # gamma_post_ffn0
        ptr_h[53].unsafe_bitcast[Float16](),  # gamma_next0
        ptr_h[54].unsafe_bitcast[Float16](),  # layer_scalar0
        ptr_h[55].unsafe_bitcast[UInt8](),  # qkv_w1
        ptr_h[56].unsafe_bitcast[UInt8](),  # o_w1
        ptr_h[57].unsafe_bitcast[Float16](),  # q_gamma1
        ptr_h[58].unsafe_bitcast[Float16](),  # k_gamma1
        ptr_h[59].unsafe_bitcast[Int32](),  # router_idx1
        ptr_h[60].unsafe_bitcast[Float16](),  # gamma_post1
        ptr_h[61].unsafe_bitcast[Float16](),  # gamma_ffn1
        ptr_h[62].unsafe_bitcast[Float16](),  # gamma_exp1
        ptr_h[63].unsafe_bitcast[Float16](),  # router_scale1
        ptr_h[64].unsafe_bitcast[Float16](),  # router_w1
        ptr_h[65].unsafe_bitcast[Float16](),  # per_expert_scale1
        ptr_h[66].unsafe_bitcast[UInt8](),  # W_sgu1
        ptr_h[67].unsafe_bitcast[UInt8](),  # W_sdn1
        ptr_h[68].unsafe_bitcast[UInt8](),  # W_egu1
        ptr_h[69].unsafe_bitcast[UInt8](),  # W_edn1
        ptr_h[70].unsafe_bitcast[Float16](),  # gamma_mlp1
        ptr_h[71].unsafe_bitcast[Float16](),  # gamma_moe1
        ptr_h[72].unsafe_bitcast[Float16](),  # gamma_post_ffn1
        ptr_h[73].unsafe_bitcast[Float16](),  # gamma_next1
        ptr_h[74].unsafe_bitcast[Float16](),  # layer_scalar1
        ptr_h[75].unsafe_bitcast[UInt8](),  # qkv_w2
        ptr_h[76].unsafe_bitcast[UInt8](),  # o_w2
        ptr_h[77].unsafe_bitcast[Float16](),  # q_gamma2
        ptr_h[78].unsafe_bitcast[Float16](),  # k_gamma2
        ptr_h[79].unsafe_bitcast[Int32](),  # router_idx2
        ptr_h[80].unsafe_bitcast[Float16](),  # gamma_post2
        ptr_h[81].unsafe_bitcast[Float16](),  # gamma_ffn2
        ptr_h[82].unsafe_bitcast[Float16](),  # gamma_exp2
        ptr_h[83].unsafe_bitcast[Float16](),  # router_scale2
        ptr_h[84].unsafe_bitcast[Float16](),  # router_w2
        ptr_h[85].unsafe_bitcast[Float16](),  # per_expert_scale2
        ptr_h[86].unsafe_bitcast[UInt8](),  # W_sgu2
        ptr_h[87].unsafe_bitcast[UInt8](),  # W_sdn2
        ptr_h[88].unsafe_bitcast[UInt8](),  # W_egu2
        ptr_h[89].unsafe_bitcast[UInt8](),  # W_edn2
        ptr_h[90].unsafe_bitcast[Float16](),  # gamma_mlp2
        ptr_h[91].unsafe_bitcast[Float16](),  # gamma_moe2
        ptr_h[92].unsafe_bitcast[Float16](),  # gamma_post_ffn2
        ptr_h[93].unsafe_bitcast[Float16](),  # gamma_next2
        ptr_h[94].unsafe_bitcast[Float16](),  # layer_scalar2
        ptr_h[95].unsafe_bitcast[Float16](),  # attn_ws: one-row stand-in
        ints_h[0],  # batch_size
        ints_h[1],  # num_rows
        ints_h[2],  # hidden
        ints_h[3],  # inter
        ints_h[4],  # moe_dim
        ints_h[5],  # n_ranks: gates the collectives, never an address
        ints_h[6],  # num_layers_l
        ints_h[7],  # max_pages_l
        ints_h[8],  # num_layers_g
        ints_h[9],  # max_pages_g
        ints_h[10],  # layer_idx0
        ints_h[11],  # layer_idx1
        ints_h[12],  # layer_idx2
        f32_h[0],  # qk_norm_eps
        f32_h[1],  # eps_post
        f32_h[2],  # eps_ffn
        f32_h[3],  # eps_exp
        f32_h[4],  # eps_gate
        f32_h[5],  # eps_mlp
        f32_h[6],  # eps_moe
        f32_h[7],  # eps_post_ffn
        f32_h[8],  # eps_next
        f32_h[9],  # eps_in
        f16_h[0],  # scale_l
        f16_h[1],  # scale_g
        f16_h[2],  # root
        data_descs,
        tcm_descs,
        sig_descs,
        grid_dim=Dim(_LAYER_CORES),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    # The launch reads these lists only through their addresses; keep them
    # alive past the launch.
    _ = ints_h^
    _ = f32_h^
    _ = f16_h^
    _ = data_descs^
    _ = tcm_descs^
    _ = sig_descs^


def _layer_group_execute[
    cache_is_int8: Bool,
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
    eps_in: Float32,
    pre_norm: Bool,
    loss_scale_recip_shared: Int,
    loss_scale_recip_moe: Int,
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
    router_idx0: TileTensor[mut=True, DType.int32, address_space=.generic, ...],
    router_idx1: TileTensor[mut=True, DType.int32, address_space=.generic, ...],
    router_idx2: TileTensor[mut=True, DType.int32, address_space=.generic, ...],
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
    input_row_offsets: TileTensor[DType.uint32, address_space=.generic, ...],
    residual: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_in: TileTensor[DType.float16, address_space=.generic, ...],
    freqs_cis_l: TileTensor[DType.float16, address_space=.generic, ...],
    kv_blocks_l: KVCacheArg[DType.float16, deferred_kv],
    kv_dims_l: StaticTuple[Int, 4],
    cache_lengths_l: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_lookup_table_l: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_scales_l: Pointer[Float16, MutUnsafeAnyOrigin],
    scale_l: Float32,
    freqs_cis_g: TileTensor[DType.float16, address_space=.generic, ...],
    kv_blocks_g: KVCacheArg[DType.float16, deferred_kv],
    kv_dims_g: StaticTuple[Int, 4],
    cache_lengths_g: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_lookup_table_g: TileTensor[DType.uint32, address_space=.generic, ...],
    kv_scales_g: Pointer[Float16, MutUnsafeAnyOrigin],
    scale_g: Float32,
    qkv_w0: TileTensor[DType.uint16, address_space=.generic, ...],
    o_w0: TileTensor[DType.uint16, address_space=.generic, ...],
    q_gamma0: TileTensor[DType.float16, address_space=.generic, ...],
    k_gamma0: TileTensor[DType.float16, address_space=.generic, ...],
    layer_idx0: UInt32,
    gamma_post_attn0: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_pre_ffn0: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_pre_expert0: TileTensor[DType.float16, address_space=.generic, ...],
    router_scale0: TileTensor[DType.float16, address_space=.generic, ...],
    router_w0: TileTensor[DType.float16, address_space=.generic, ...],
    per_expert_scale0: TileTensor[DType.float16, address_space=.generic, ...],
    w_shared_gate_up0: TileTensor[DType.uint16, address_space=.generic, ...],
    w_shared_down0: TileTensor[DType.uint16, address_space=.generic, ...],
    w_gate_up0: TileTensor[DType.uint16, address_space=.generic, ...],
    w_down0: TileTensor[DType.uint16, address_space=.generic, ...],
    gamma_mlp0: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_moe0: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_post_ffn0: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_next0: TileTensor[DType.float16, address_space=.generic, ...],
    layer_scalar0: TileTensor[DType.float16, address_space=.generic, ...],
    qkv_w1: TileTensor[DType.uint16, address_space=.generic, ...],
    o_w1: TileTensor[DType.uint16, address_space=.generic, ...],
    q_gamma1: TileTensor[DType.float16, address_space=.generic, ...],
    k_gamma1: TileTensor[DType.float16, address_space=.generic, ...],
    layer_idx1: UInt32,
    gamma_post_attn1: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_pre_ffn1: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_pre_expert1: TileTensor[DType.float16, address_space=.generic, ...],
    router_scale1: TileTensor[DType.float16, address_space=.generic, ...],
    router_w1: TileTensor[DType.float16, address_space=.generic, ...],
    per_expert_scale1: TileTensor[DType.float16, address_space=.generic, ...],
    w_shared_gate_up1: TileTensor[DType.uint16, address_space=.generic, ...],
    w_shared_down1: TileTensor[DType.uint16, address_space=.generic, ...],
    w_gate_up1: TileTensor[DType.uint16, address_space=.generic, ...],
    w_down1: TileTensor[DType.uint16, address_space=.generic, ...],
    gamma_mlp1: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_moe1: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_post_ffn1: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_next1: TileTensor[DType.float16, address_space=.generic, ...],
    layer_scalar1: TileTensor[DType.float16, address_space=.generic, ...],
    qkv_w2: TileTensor[DType.uint16, address_space=.generic, ...],
    o_w2: TileTensor[DType.uint16, address_space=.generic, ...],
    q_gamma2: TileTensor[DType.float16, address_space=.generic, ...],
    k_gamma2: TileTensor[DType.float16, address_space=.generic, ...],
    layer_idx2: UInt32,
    gamma_post_attn2: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_pre_ffn2: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_pre_expert2: TileTensor[DType.float16, address_space=.generic, ...],
    router_scale2: TileTensor[DType.float16, address_space=.generic, ...],
    router_w2: TileTensor[DType.float16, address_space=.generic, ...],
    per_expert_scale2: TileTensor[DType.float16, address_space=.generic, ...],
    w_shared_gate_up2: TileTensor[DType.uint16, address_space=.generic, ...],
    w_shared_down2: TileTensor[DType.uint16, address_space=.generic, ...],
    w_gate_up2: TileTensor[DType.uint16, address_space=.generic, ...],
    w_down2: TileTensor[DType.uint16, address_space=.generic, ...],
    gamma_mlp2: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_moe2: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_post_ffn2: TileTensor[DType.float16, address_space=.generic, ...],
    gamma_next2: TileTensor[DType.float16, address_space=.generic, ...],
    layer_scalar2: TileTensor[DType.float16, address_space=.generic, ...],
    moe_dim_scalar: UInt32,
    ctx: DeviceContext,
) raises:
    """Shape checks, then one launch when the step is a decode step every
    layer fuses (`_layer_fusable` for one row, `_layer_rows_fusable` for
    more), else each layer's unfused path in order. `kv_dims_k` is kind
    `k`'s cache (num_layers, page_size, n_kv_heads, head_dim)."""
    comptime assert attn_out.rank == 2
    comptime assert qkv_out.rank == 2
    comptime assert xq_out.rank == 2
    comptime assert heads_out.rank == 2
    comptime assert c.rank == 2
    comptime assert residual_out.rank == 2
    comptime assert mlp_in.rank == 2
    comptime assert expert_in.rank == 2
    comptime assert router_idx0.rank == 2
    comptime assert router_idx1.rank == 2
    comptime assert router_idx2.rank == 2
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
    comptime assert input_row_offsets.rank == 1
    comptime assert residual.rank == 2
    comptime assert gamma_in.rank == 1
    comptime assert freqs_cis_l.rank == 2
    comptime assert cache_lengths_l.rank == 1
    comptime assert kv_lookup_table_l.rank == 2
    comptime assert freqs_cis_g.rank == 2
    comptime assert cache_lengths_g.rank == 1
    comptime assert kv_lookup_table_g.rank == 2
    comptime assert qkv_w0.rank == 2
    comptime assert o_w0.rank == 2
    comptime assert q_gamma0.rank == 1
    comptime assert k_gamma0.rank == 1
    comptime assert gamma_post_attn0.rank == 1
    comptime assert gamma_pre_ffn0.rank == 1
    comptime assert gamma_pre_expert0.rank == 1
    comptime assert router_scale0.rank == 1
    comptime assert router_w0.rank == 2
    comptime assert per_expert_scale0.rank == 1
    comptime assert w_shared_gate_up0.rank == 2
    comptime assert w_shared_down0.rank == 2
    comptime assert w_gate_up0.rank == 3
    comptime assert w_down0.rank == 3
    comptime assert gamma_mlp0.rank == 1
    comptime assert gamma_moe0.rank == 1
    comptime assert gamma_post_ffn0.rank == 1
    comptime assert gamma_next0.rank == 1
    comptime assert layer_scalar0.rank == 1
    comptime assert qkv_w1.rank == 2
    comptime assert o_w1.rank == 2
    comptime assert q_gamma1.rank == 1
    comptime assert k_gamma1.rank == 1
    comptime assert gamma_post_attn1.rank == 1
    comptime assert gamma_pre_ffn1.rank == 1
    comptime assert gamma_pre_expert1.rank == 1
    comptime assert router_scale1.rank == 1
    comptime assert router_w1.rank == 2
    comptime assert per_expert_scale1.rank == 1
    comptime assert w_shared_gate_up1.rank == 2
    comptime assert w_shared_down1.rank == 2
    comptime assert w_gate_up1.rank == 3
    comptime assert w_down1.rank == 3
    comptime assert gamma_mlp1.rank == 1
    comptime assert gamma_moe1.rank == 1
    comptime assert gamma_post_ffn1.rank == 1
    comptime assert gamma_next1.rank == 1
    comptime assert layer_scalar1.rank == 1
    comptime assert qkv_w2.rank == 2
    comptime assert o_w2.rank == 2
    comptime assert q_gamma2.rank == 1
    comptime assert k_gamma2.rank == 1
    comptime assert gamma_post_attn2.rank == 1
    comptime assert gamma_pre_ffn2.rank == 1
    comptime assert gamma_pre_expert2.rank == 1
    comptime assert router_scale2.rank == 1
    comptime assert router_w2.rank == 2
    comptime assert per_expert_scale2.rank == 1
    comptime assert w_shared_gate_up2.rank == 2
    comptime assert w_shared_down2.rank == 2
    comptime assert w_gate_up2.rank == 3
    comptime assert w_down2.rank == 3
    comptime assert gamma_mlp2.rank == 1
    comptime assert gamma_moe2.rank == 1
    comptime assert gamma_post_ffn2.rank == 1
    comptime assert gamma_next2.rank == 1
    comptime assert layer_scalar2.rank == 1
    comptime assert (
        num_experts > 0 and top_k > 0 and inter > 0
    ), "gemma4_moe_layer_group: bad params"
    comptime local_window = local_window_size if local_window_size > 0 else 0
    comptime global_window = (
        global_window_size if global_window_size > 0 else 0
    )
    comptime gelu_scale_s = 1.0 / Float64(loss_scale_recip_shared)
    comptime gelu_scale_e = 1.0 / Float64(loss_scale_recip_moe)
    var hidden = Int(normed.dim[1]())
    var num_rows = Int(normed.dim[0]())
    # The fused launch calls the router GEMV directly, which has no K tail,
    # so it needs the dispatch's own length check.
    if hidden % _VEC_W != 0:
        raise Error(op, ": hidden must be a multiple of 64")
    var moe_dim = Int(moe_dim_scalar)
    var total = num_rows * top_k
    if moe_dim <= 0:
        raise Error(op, ": moe_dim must be positive")
    comptime if ((kinds >> 0) & 1) == 1:
        _check_attn_operands[
            n_heads=global_n_heads,
            head_dim=global_head_dim,
            n_kv_heads=global_n_kv_heads,
            page_size=page_size,
            k_eq_v=global_k_eq_v,
        ](
            op,
            hidden,
            kv_dims_g[1],
            kv_dims_g[2],
            kv_dims_g[3],
            Int(qkv_w0.dim[0]()) * Int(qkv_w0.dim[1]()) * 2,
            Int(o_w0.dim[0]()) * Int(o_w0.dim[1]()) * 2,
        )
    else:
        _check_attn_operands[
            n_heads=local_n_heads,
            head_dim=local_head_dim,
            n_kv_heads=local_n_kv_heads,
            page_size=page_size,
            k_eq_v=local_k_eq_v,
        ](
            op,
            hidden,
            kv_dims_l[1],
            kv_dims_l[2],
            kv_dims_l[3],
            Int(qkv_w0.dim[0]()) * Int(qkv_w0.dim[1]()) * 2,
            Int(o_w0.dim[0]()) * Int(o_w0.dim[1]()) * 2,
        )
    comptime if ((kinds >> 1) & 1) == 1:
        _check_attn_operands[
            n_heads=global_n_heads,
            head_dim=global_head_dim,
            n_kv_heads=global_n_kv_heads,
            page_size=page_size,
            k_eq_v=global_k_eq_v,
        ](
            op,
            hidden,
            kv_dims_g[1],
            kv_dims_g[2],
            kv_dims_g[3],
            Int(qkv_w1.dim[0]()) * Int(qkv_w1.dim[1]()) * 2,
            Int(o_w1.dim[0]()) * Int(o_w1.dim[1]()) * 2,
        )
    else:
        _check_attn_operands[
            n_heads=local_n_heads,
            head_dim=local_head_dim,
            n_kv_heads=local_n_kv_heads,
            page_size=page_size,
            k_eq_v=local_k_eq_v,
        ](
            op,
            hidden,
            kv_dims_l[1],
            kv_dims_l[2],
            kv_dims_l[3],
            Int(qkv_w1.dim[0]()) * Int(qkv_w1.dim[1]()) * 2,
            Int(o_w1.dim[0]()) * Int(o_w1.dim[1]()) * 2,
        )
    comptime if ((kinds >> 2) & 1) == 1:
        _check_attn_operands[
            n_heads=global_n_heads,
            head_dim=global_head_dim,
            n_kv_heads=global_n_kv_heads,
            page_size=page_size,
            k_eq_v=global_k_eq_v,
        ](
            op,
            hidden,
            kv_dims_g[1],
            kv_dims_g[2],
            kv_dims_g[3],
            Int(qkv_w2.dim[0]()) * Int(qkv_w2.dim[1]()) * 2,
            Int(o_w2.dim[0]()) * Int(o_w2.dim[1]()) * 2,
        )
    else:
        _check_attn_operands[
            n_heads=local_n_heads,
            head_dim=local_head_dim,
            n_kv_heads=local_n_kv_heads,
            page_size=page_size,
            k_eq_v=local_k_eq_v,
        ](
            op,
            hidden,
            kv_dims_l[1],
            kv_dims_l[2],
            kv_dims_l[3],
            Int(qkv_w2.dim[0]()) * Int(qkv_w2.dim[1]()) * 2,
            Int(o_w2.dim[0]()) * Int(o_w2.dim[1]()) * 2,
        )
    # The scratch outputs serve both kinds, so they take the wider one.
    comptime local_q = local_n_heads * local_head_dim
    comptime global_q = global_n_heads * global_head_dim
    comptime local_qkv = local_q + local_n_kv_heads * local_head_dim * (
        1 if local_k_eq_v else 2
    )
    comptime global_qkv = global_q + global_n_kv_heads * global_head_dim * (
        1 if global_k_eq_v else 2
    )
    if (
        Int(qkv_out.dim[1]()) < max(local_qkv, global_qkv)
        or Int(xq_out.dim[1]()) < max(local_q, global_q)
        or Int(heads_out.dim[1]()) < max(local_q, global_q)
        or Int(qkv_out.dim[0]()) != num_rows
        or Int(xq_out.dim[0]()) != num_rows
        or Int(heads_out.dim[0]()) != num_rows
    ):
        raise Error(op, ": an attention scratch output is too narrow")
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
        or Int(router_weight.dim[0]()) != num_rows
        or Int(router_weight.dim[1]()) != top_k
        or Int(expert_start_indices.dim[0]()) != num_experts + 1
        or Int(expert_ids.dim[0]()) != num_experts
        or Int(expert_usage_stats.dim[0]()) != 2
        or Int(restore_token_order.dim[0]()) != total
        or Int(token_expert_order.dim[0]()) != total
        or Int(router_idx0.dim[0]()) != num_rows
        or Int(router_idx0.dim[1]()) != top_k
        or Int(router_idx1.dim[0]()) != num_rows
        or Int(router_idx1.dim[1]()) != top_k
        or Int(router_idx2.dim[0]()) != num_rows
        or Int(router_idx2.dim[1]()) != top_k
    ):
        raise Error(op, ": a routing tensor's shape is off")
    if Int(gamma_in.dim[0]()) != hidden:
        raise Error(op, ": gamma_in must be [hidden]")
    if (
        Int(gamma_post_attn0.dim[0]()) != hidden
        or Int(gamma_pre_ffn0.dim[0]()) != hidden
        or Int(gamma_pre_expert0.dim[0]()) != hidden
        or Int(router_scale0.dim[0]()) != hidden
        or Int(gamma_mlp0.dim[0]()) != hidden
        or Int(gamma_moe0.dim[0]()) != hidden
        or Int(gamma_post_ffn0.dim[0]()) != hidden
        or Int(gamma_next0.dim[0]()) != hidden
        or Int(router_w0.dim[0]()) != num_experts
        or Int(router_w0.dim[1]()) != hidden
        or Int(per_expert_scale0.dim[0]()) != num_experts
    ):
        raise Error(op, ": layer 0's gammas or router weights are off")
    if (
        Int(gamma_post_attn1.dim[0]()) != hidden
        or Int(gamma_pre_ffn1.dim[0]()) != hidden
        or Int(gamma_pre_expert1.dim[0]()) != hidden
        or Int(router_scale1.dim[0]()) != hidden
        or Int(gamma_mlp1.dim[0]()) != hidden
        or Int(gamma_moe1.dim[0]()) != hidden
        or Int(gamma_post_ffn1.dim[0]()) != hidden
        or Int(gamma_next1.dim[0]()) != hidden
        or Int(router_w1.dim[0]()) != num_experts
        or Int(router_w1.dim[1]()) != hidden
        or Int(per_expert_scale1.dim[0]()) != num_experts
    ):
        raise Error(op, ": layer 1's gammas or router weights are off")
    if (
        Int(gamma_post_attn2.dim[0]()) != hidden
        or Int(gamma_pre_ffn2.dim[0]()) != hidden
        or Int(gamma_pre_expert2.dim[0]()) != hidden
        or Int(router_scale2.dim[0]()) != hidden
        or Int(gamma_mlp2.dim[0]()) != hidden
        or Int(gamma_moe2.dim[0]()) != hidden
        or Int(gamma_post_ffn2.dim[0]()) != hidden
        or Int(gamma_next2.dim[0]()) != hidden
        or Int(router_w2.dim[0]()) != num_experts
        or Int(router_w2.dim[1]()) != hidden
        or Int(per_expert_scale2.dim[0]()) != num_experts
    ):
        raise Error(op, ": layer 2's gammas or router weights are off")
    if num_ranks > 1:
        _ar_require_pow2["gemma4_moe_layer_group"](num_ranks)

    var batch_size = Int(input_row_offsets.dim[0]()) - 1
    var max_pages_l = Int(kv_lookup_table_l.dim[1]())
    var max_pages_g = Int(kv_lookup_table_g.dim[1]())
    comptime max_batch = fa_paged_max_batch[dma_kv]
    comptime max_lut_pages = fa_paged_max_lut_pages_per_seq[dma_kv]
    check_fa_paged_table(op, batch_size, max_pages_l, max_batch, max_lut_pages)
    check_fa_paged_table(op, batch_size, max_pages_g, max_batch, max_lut_pages)
    var qk_norm_eps = Float32(1) / Float32(eps_recip)
    var normed_p = (
        normed.as_unsafe_any_origin().unsafe_ptr().unsafe_mut_cast[True]()
    )
    comptime if pre_norm:
        normed_p = (
            normed_next.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
    comptime glob0 = ((kinds >> 0) & 1) == 1
    var ptrs0 = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR](
        attn_out.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        normed_p.unsafe_bitcast[NoneType](),
        qkv_w0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        o_w0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        (
            freqs_cis_g.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[
                NoneType
            ]() if glob0 else freqs_cis_l.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
        ),
        input_row_offsets.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        (
            cache_lengths_g.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[
                NoneType
            ]() if glob0 else cache_lengths_l.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
        ),
        _kv_ptr_slot[deferred_kv](
            (kv_blocks_g if glob0 else kv_blocks_l),
            (
                kv_lookup_table_g.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[
                    True
                ]() if glob0 else kv_lookup_table_l.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            ),
        ),
        (
            kv_lookup_table_g.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[
                NoneType
            ]() if glob0 else kv_lookup_table_l.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
        ),
        q_gamma0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        k_gamma0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        (
            kv_scales_g.unsafe_bitcast[
                NoneType
            ]() if glob0 else kv_scales_l.unsafe_bitcast[NoneType]()
        ),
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
        router_idx0.as_unsafe_any_origin()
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
        gamma_post_attn0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_pre_ffn0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_pre_expert0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        router_scale0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        router_w0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        per_expert_scale0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_shared_gate_up0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_shared_down0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_gate_up0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_down0.as_unsafe_any_origin()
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
        gamma_mlp0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_moe0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_post_ffn0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_next0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        layer_scalar0.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_in.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
    )
    var ints0 = StaticTuple[Int, 9](
        hidden,
        batch_size,
        kv_dims_g[0] if glob0 else kv_dims_l[0],
        Int(kv_lookup_table_g.dim[1]()) if glob0 else Int(
            kv_lookup_table_l.dim[1]()
        ),
        Int(layer_idx0),
        num_rows,
        hidden,
        inter,
        moe_dim,
    )
    var f32s0 = StaticTuple[Float32, 10](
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
    var f16s0 = StaticTuple[Float16, 2](
        (scale_g if glob0 else scale_l).cast[.float16](), Float16(root)
    )
    comptime glob1 = ((kinds >> 1) & 1) == 1
    var ptrs1 = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR](
        attn_out.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        normed_next.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        qkv_w1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        o_w1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        (
            freqs_cis_g.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[
                NoneType
            ]() if glob1 else freqs_cis_l.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
        ),
        input_row_offsets.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        (
            cache_lengths_g.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[
                NoneType
            ]() if glob1 else cache_lengths_l.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
        ),
        _kv_ptr_slot[deferred_kv](
            (kv_blocks_g if glob1 else kv_blocks_l),
            (
                kv_lookup_table_g.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[
                    True
                ]() if glob1 else kv_lookup_table_l.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            ),
        ),
        (
            kv_lookup_table_g.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[
                NoneType
            ]() if glob1 else kv_lookup_table_l.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
        ),
        q_gamma1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        k_gamma1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        (
            kv_scales_g.unsafe_bitcast[
                NoneType
            ]() if glob1 else kv_scales_l.unsafe_bitcast[NoneType]()
        ),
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
        router_idx1.as_unsafe_any_origin()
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
        residual_next.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_post_attn1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_pre_ffn1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_pre_expert1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        router_scale1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        router_w1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        per_expert_scale1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_shared_gate_up1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_shared_down1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_gate_up1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_down1.as_unsafe_any_origin()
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
        gamma_mlp1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_moe1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_post_ffn1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_next1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        layer_scalar1.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_in.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
    )
    var ints1 = StaticTuple[Int, 9](
        hidden,
        batch_size,
        kv_dims_g[0] if glob1 else kv_dims_l[0],
        Int(kv_lookup_table_g.dim[1]()) if glob1 else Int(
            kv_lookup_table_l.dim[1]()
        ),
        Int(layer_idx1),
        num_rows,
        hidden,
        inter,
        moe_dim,
    )
    var f32s1 = StaticTuple[Float32, 10](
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
    var f16s1 = StaticTuple[Float16, 2](
        (scale_g if glob1 else scale_l).cast[.float16](), Float16(root)
    )
    comptime glob2 = ((kinds >> 2) & 1) == 1
    var ptrs2 = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR](
        attn_out.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        normed_next.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        qkv_w2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        o_w2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        (
            freqs_cis_g.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[
                NoneType
            ]() if glob2 else freqs_cis_l.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
        ),
        input_row_offsets.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        (
            cache_lengths_g.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[
                NoneType
            ]() if glob2 else cache_lengths_l.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
        ),
        _kv_ptr_slot[deferred_kv](
            (kv_blocks_g if glob2 else kv_blocks_l),
            (
                kv_lookup_table_g.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[
                    True
                ]() if glob2 else kv_lookup_table_l.as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
            ),
        ),
        (
            kv_lookup_table_g.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[
                NoneType
            ]() if glob2 else kv_lookup_table_l.as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[NoneType]()
        ),
        q_gamma2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        k_gamma2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        (
            kv_scales_g.unsafe_bitcast[
                NoneType
            ]() if glob2 else kv_scales_l.unsafe_bitcast[NoneType]()
        ),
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
        router_idx2.as_unsafe_any_origin()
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
        residual_next.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_post_attn2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_pre_ffn2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_pre_expert2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        router_scale2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        router_w2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        per_expert_scale2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_shared_gate_up2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_shared_down2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_gate_up2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        w_down2.as_unsafe_any_origin()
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
        gamma_mlp2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_moe2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_post_ffn2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_next2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        layer_scalar2.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
        gamma_in.as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType](),
    )
    var ints2 = StaticTuple[Int, 9](
        hidden,
        batch_size,
        kv_dims_g[0] if glob2 else kv_dims_l[0],
        Int(kv_lookup_table_g.dim[1]()) if glob2 else Int(
            kv_lookup_table_l.dim[1]()
        ),
        Int(layer_idx2),
        num_rows,
        hidden,
        inter,
        moe_dim,
    )
    var f32s2 = StaticTuple[Float32, 10](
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
    var f16s2 = StaticTuple[Float16, 2](
        (scale_g if glob2 else scale_l).cast[.float16](), Float16(root)
    )
    var ptrs = StaticTuple[
        StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR], _LAYER_GROUP
    ](ptrs0, ptrs1, ptrs2)
    var ints = StaticTuple[StaticTuple[Int, 9], _LAYER_GROUP](
        ints0, ints1, ints2
    )
    var f32s = StaticTuple[StaticTuple[Float32, 10], _LAYER_GROUP](
        f32s0, f32s1, f32s2
    )
    var f16s = StaticTuple[StaticTuple[Float16, 2], _LAYER_GROUP](
        f16s0, f16s1, f16s2
    )
    var fused = _layer_fusable(
        num_rows, num_experts, top_k, hidden, inter, moe_dim
    ) and (
        not dma_kv
        or _fused_decode_table_fits(batch_size, max(max_pages_l, max_pages_g))
    )
    if fused:
        comptime if deferred_kv:
            _layer_group_launch_deferred[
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
                kv_blocks_l,
                kv_blocks_g,
                ints,
                f32s,
                f16s,
                UInt32(rank_id),
                UInt32(num_ranks),
            )
        else:
            _layer_group_launch[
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
        return
    comptime if not deferred_kv:
        var max_pages = 0
        comptime for j in range(_LAYER_GROUP):
            max_pages = max(max_pages, ints[j][3])
        var multi_ok = (
            local_head_dim % 64 == 0
            and global_head_dim % 64 == 0
            and _layer_rows_ranks_ok(num_ranks)
        )
        var rows_ok = multi_ok and _layer_rows_fusable(
            num_rows,
            batch_size,
            num_experts,
            top_k,
            hidden,
            inter,
            moe_dim,
            max_pages,
        )
        var mega_ok = multi_ok and _layer_rows_mega_fusable[top_k](
            num_rows,
            batch_size,
            num_experts,
            hidden,
            moe_dim,
            max_pages,
        )
        if mega_ok and (
            not rows_ok or num_rows >= _layer_rows_mega_min(num_ranks)
        ):
            _layer_group_launch[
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
                cache_is_int8=cache_is_int8,
                E=num_experts,
                TOP_K=top_k,
                gelu_scale_s=gelu_scale_s,
                gelu_scale_e=gelu_scale_e,
                next_norm=next_norm,
                pre_norm=pre_norm,
                act_s=act_s,
                act_e=act_e,
                multi_row=True,
                mega_ffn=True,
                dma_kv=dma_kv,
            ](ctx, ptrs, ints, f32s, f16s, UInt32(rank_id), UInt32(num_ranks))
            return
        if rows_ok:
            _layer_group_launch[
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
                cache_is_int8=cache_is_int8,
                E=num_experts,
                TOP_K=top_k,
                gelu_scale_s=gelu_scale_s,
                gelu_scale_e=gelu_scale_e,
                next_norm=next_norm,
                pre_norm=pre_norm,
                act_s=act_s,
                act_e=act_e,
                multi_row=True,
                dma_kv=dma_kv,
            ](ctx, ptrs, ints, f32s, f16s, UInt32(rank_id), UInt32(num_ranks))
            return
    comptime for j in range(_LAYER_GROUP):
        comptime glob = ((kinds >> j) & 1) == 1
        _layer_unfused[
            n_heads=global_n_heads if glob else local_n_heads,
            head_dim=global_head_dim if glob else local_head_dim,
            n_kv_heads=global_n_kv_heads if glob else local_n_kv_heads,
            page_size=page_size,
            local_window=global_window if glob else local_window,
            interleaved=global_interleaved if glob else local_interleaved,
            k_eq_v=global_k_eq_v if glob else local_k_eq_v,
            cache_is_int8=cache_is_int8,
            E=num_experts,
            TOP_K=top_k,
            loss_scale_recip_shared=loss_scale_recip_shared,
            loss_scale_recip_moe=loss_scale_recip_moe,
            next_norm=next_norm or j < _LAYER_GROUP - 1,
            pre_norm=pre_norm and j == 0,
            act_s=act_s,
            act_e=act_e,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ](
            ctx,
            ptrs[j],
            ints[j],
            f32s[j],
            f16s[j],
            rank_id,
            num_ranks,
            (kv_blocks_g if glob else kv_blocks_l),
        )


@extensibility.register("moe.gemma4_moe_layer_group", DRAGONFLY)
struct Gemma4MoeLayerGroup:
    """Three Gemma4 MoE decoder layers as one launch, fp16 KV cache; see
    the module docstring. Outputs are one layer's scratch outputs, shared
    by the three, with each layer's `router_idx` after `expert_in`, then
    the last layer's `normed_next` and `residual_next`. Operands are the
    first layer's `normed`, the row offsets, its `residual` and input gamma,
    then each kind's (sliding, global) RoPE table, cache, cache lengths,
    page table and attention scale, then each layer's attention weights and
    gammas, layer index, MoE gammas and weights and tail gammas, then
    `moe_dim`."""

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
        router_idx0: Some[Output & Tensor],
        router_idx1: Some[Output & Tensor],
        router_idx2: Some[Output & Tensor],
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
        input_row_offsets: Some[Input & Tensor],
        residual: Some[Input & Tensor],
        gamma_in: Some[Input & Tensor],
        freqs_cis_l: Some[Input & Tensor],
        kv_blocks_l: Some[MutableInput & Tensor],
        cache_lengths_l: Some[Input & Tensor],
        kv_lookup_table_l: Some[Input & Tensor],
        scale_l: Float32,
        freqs_cis_g: Some[Input & Tensor],
        kv_blocks_g: Some[MutableInput & Tensor],
        cache_lengths_g: Some[Input & Tensor],
        kv_lookup_table_g: Some[Input & Tensor],
        scale_g: Float32,
        qkv_w0: Some[Input & Tensor],
        o_w0: Some[Input & Tensor],
        q_gamma0: Some[Input & Tensor],
        k_gamma0: Some[Input & Tensor],
        layer_idx0: UInt32,
        gamma_post_attn0: Some[Input & Tensor],
        gamma_pre_ffn0: Some[Input & Tensor],
        gamma_pre_expert0: Some[Input & Tensor],
        router_scale0: Some[Input & Tensor],
        router_w0: Some[Input & Tensor],
        per_expert_scale0: Some[Input & Tensor],
        w_shared_gate_up0: Some[Input & Tensor],
        w_shared_down0: Some[Input & Tensor],
        w_gate_up0: Some[Input & Tensor],
        w_down0: Some[Input & Tensor],
        gamma_mlp0: Some[Input & Tensor],
        gamma_moe0: Some[Input & Tensor],
        gamma_post_ffn0: Some[Input & Tensor],
        gamma_next0: Some[Input & Tensor],
        layer_scalar0: Some[Input & Tensor],
        qkv_w1: Some[Input & Tensor],
        o_w1: Some[Input & Tensor],
        q_gamma1: Some[Input & Tensor],
        k_gamma1: Some[Input & Tensor],
        layer_idx1: UInt32,
        gamma_post_attn1: Some[Input & Tensor],
        gamma_pre_ffn1: Some[Input & Tensor],
        gamma_pre_expert1: Some[Input & Tensor],
        router_scale1: Some[Input & Tensor],
        router_w1: Some[Input & Tensor],
        per_expert_scale1: Some[Input & Tensor],
        w_shared_gate_up1: Some[Input & Tensor],
        w_shared_down1: Some[Input & Tensor],
        w_gate_up1: Some[Input & Tensor],
        w_down1: Some[Input & Tensor],
        gamma_mlp1: Some[Input & Tensor],
        gamma_moe1: Some[Input & Tensor],
        gamma_post_ffn1: Some[Input & Tensor],
        gamma_next1: Some[Input & Tensor],
        layer_scalar1: Some[Input & Tensor],
        qkv_w2: Some[Input & Tensor],
        o_w2: Some[Input & Tensor],
        q_gamma2: Some[Input & Tensor],
        k_gamma2: Some[Input & Tensor],
        layer_idx2: UInt32,
        gamma_post_attn2: Some[Input & Tensor],
        gamma_pre_ffn2: Some[Input & Tensor],
        gamma_pre_expert2: Some[Input & Tensor],
        router_scale2: Some[Input & Tensor],
        router_w2: Some[Input & Tensor],
        per_expert_scale2: Some[Input & Tensor],
        w_shared_gate_up2: Some[Input & Tensor],
        w_shared_down2: Some[Input & Tensor],
        w_gate_up2: Some[Input & Tensor],
        w_down2: Some[Input & Tensor],
        gamma_mlp2: Some[Input & Tensor],
        gamma_moe2: Some[Input & Tensor],
        gamma_post_ffn2: Some[Input & Tensor],
        gamma_next2: Some[Input & Tensor],
        layer_scalar2: Some[Input & Tensor],
        moe_dim_scalar: UInt32,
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
        comptime assert conforms_to(type_of(router_idx0), TileTensorable)
        comptime assert conforms_to(type_of(router_idx1), TileTensorable)
        comptime assert conforms_to(type_of(router_idx2), TileTensorable)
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
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(residual), TileTensorable)
        comptime assert conforms_to(type_of(gamma_in), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis_l), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks_l), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths_l), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table_l), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis_g), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks_g), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths_g), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table_g), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w0), TileTensorable)
        comptime assert conforms_to(type_of(o_w0), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma0), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_expert0), TileTensorable)
        comptime assert conforms_to(type_of(router_scale0), TileTensorable)
        comptime assert conforms_to(type_of(router_w0), TileTensorable)
        comptime assert conforms_to(type_of(per_expert_scale0), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_gate_up0), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_down0), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up0), TileTensorable)
        comptime assert conforms_to(type_of(w_down0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_mlp0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_moe0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_ffn0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_next0), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar0), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w1), TileTensorable)
        comptime assert conforms_to(type_of(o_w1), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma1), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_expert1), TileTensorable)
        comptime assert conforms_to(type_of(router_scale1), TileTensorable)
        comptime assert conforms_to(type_of(router_w1), TileTensorable)
        comptime assert conforms_to(type_of(per_expert_scale1), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_gate_up1), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_down1), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up1), TileTensorable)
        comptime assert conforms_to(type_of(w_down1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_mlp1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_moe1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_ffn1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_next1), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar1), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w2), TileTensorable)
        comptime assert conforms_to(type_of(o_w2), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma2), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_expert2), TileTensorable)
        comptime assert conforms_to(type_of(router_scale2), TileTensorable)
        comptime assert conforms_to(type_of(router_w2), TileTensorable)
        comptime assert conforms_to(type_of(per_expert_scale2), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_gate_up2), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_down2), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up2), TileTensorable)
        comptime assert conforms_to(type_of(w_down2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_mlp2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_moe2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_ffn2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_next2), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar2), TileTensorable)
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
        comptime assert type_of(router_idx0).rank == 2
        comptime assert type_of(router_idx0).dtype == DType.int32
        comptime assert type_of(router_idx1).rank == 2
        comptime assert type_of(router_idx1).dtype == DType.int32
        comptime assert type_of(router_idx2).rank == 2
        comptime assert type_of(router_idx2).dtype == DType.int32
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
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(residual).rank == 2
        comptime assert type_of(residual).dtype == DType.float16
        comptime assert type_of(gamma_in).rank == 1
        comptime assert type_of(gamma_in).dtype == DType.float16
        comptime assert type_of(freqs_cis_l).rank == 2
        comptime assert type_of(freqs_cis_l).dtype == DType.float16
        comptime assert type_of(kv_blocks_l).rank == 6
        comptime assert type_of(kv_blocks_l).dtype == DType.float16
        comptime assert type_of(cache_lengths_l).rank == 1
        comptime assert type_of(cache_lengths_l).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table_l).rank == 2
        comptime assert type_of(kv_lookup_table_l).dtype == DType.uint32
        comptime assert type_of(freqs_cis_g).rank == 2
        comptime assert type_of(freqs_cis_g).dtype == DType.float16
        comptime assert type_of(kv_blocks_g).rank == 6
        comptime assert type_of(kv_blocks_g).dtype == DType.float16
        comptime assert type_of(cache_lengths_g).rank == 1
        comptime assert type_of(cache_lengths_g).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table_g).rank == 2
        comptime assert type_of(kv_lookup_table_g).dtype == DType.uint32
        comptime assert type_of(qkv_w0).rank == 2
        comptime assert type_of(qkv_w0).dtype == DType.uint16
        comptime assert type_of(o_w0).rank == 2
        comptime assert type_of(o_w0).dtype == DType.uint16
        comptime assert type_of(q_gamma0).rank == 1
        comptime assert type_of(q_gamma0).dtype == DType.float16
        comptime assert type_of(k_gamma0).rank == 1
        comptime assert type_of(k_gamma0).dtype == DType.float16
        comptime assert type_of(gamma_post_attn0).rank == 1
        comptime assert type_of(gamma_post_attn0).dtype == DType.float16
        comptime assert type_of(gamma_pre_ffn0).rank == 1
        comptime assert type_of(gamma_pre_ffn0).dtype == DType.float16
        comptime assert type_of(gamma_pre_expert0).rank == 1
        comptime assert type_of(gamma_pre_expert0).dtype == DType.float16
        comptime assert type_of(router_scale0).rank == 1
        comptime assert type_of(router_scale0).dtype == DType.float16
        comptime assert type_of(router_w0).rank == 2
        comptime assert type_of(router_w0).dtype == DType.float16
        comptime assert type_of(per_expert_scale0).rank == 1
        comptime assert type_of(per_expert_scale0).dtype == DType.float16
        comptime assert type_of(w_shared_gate_up0).rank == 2
        comptime assert type_of(w_shared_gate_up0).dtype == DType.uint16
        comptime assert type_of(w_shared_down0).rank == 2
        comptime assert type_of(w_shared_down0).dtype == DType.uint16
        comptime assert type_of(w_gate_up0).rank == 3
        comptime assert type_of(w_gate_up0).dtype == DType.uint16
        comptime assert type_of(w_down0).rank == 3
        comptime assert type_of(w_down0).dtype == DType.uint16
        comptime assert type_of(gamma_mlp0).rank == 1
        comptime assert type_of(gamma_mlp0).dtype == DType.float16
        comptime assert type_of(gamma_moe0).rank == 1
        comptime assert type_of(gamma_moe0).dtype == DType.float16
        comptime assert type_of(gamma_post_ffn0).rank == 1
        comptime assert type_of(gamma_post_ffn0).dtype == DType.float16
        comptime assert type_of(gamma_next0).rank == 1
        comptime assert type_of(gamma_next0).dtype == DType.float16
        comptime assert type_of(layer_scalar0).rank == 1
        comptime assert type_of(layer_scalar0).dtype == DType.float16
        comptime assert type_of(qkv_w1).rank == 2
        comptime assert type_of(qkv_w1).dtype == DType.uint16
        comptime assert type_of(o_w1).rank == 2
        comptime assert type_of(o_w1).dtype == DType.uint16
        comptime assert type_of(q_gamma1).rank == 1
        comptime assert type_of(q_gamma1).dtype == DType.float16
        comptime assert type_of(k_gamma1).rank == 1
        comptime assert type_of(k_gamma1).dtype == DType.float16
        comptime assert type_of(gamma_post_attn1).rank == 1
        comptime assert type_of(gamma_post_attn1).dtype == DType.float16
        comptime assert type_of(gamma_pre_ffn1).rank == 1
        comptime assert type_of(gamma_pre_ffn1).dtype == DType.float16
        comptime assert type_of(gamma_pre_expert1).rank == 1
        comptime assert type_of(gamma_pre_expert1).dtype == DType.float16
        comptime assert type_of(router_scale1).rank == 1
        comptime assert type_of(router_scale1).dtype == DType.float16
        comptime assert type_of(router_w1).rank == 2
        comptime assert type_of(router_w1).dtype == DType.float16
        comptime assert type_of(per_expert_scale1).rank == 1
        comptime assert type_of(per_expert_scale1).dtype == DType.float16
        comptime assert type_of(w_shared_gate_up1).rank == 2
        comptime assert type_of(w_shared_gate_up1).dtype == DType.uint16
        comptime assert type_of(w_shared_down1).rank == 2
        comptime assert type_of(w_shared_down1).dtype == DType.uint16
        comptime assert type_of(w_gate_up1).rank == 3
        comptime assert type_of(w_gate_up1).dtype == DType.uint16
        comptime assert type_of(w_down1).rank == 3
        comptime assert type_of(w_down1).dtype == DType.uint16
        comptime assert type_of(gamma_mlp1).rank == 1
        comptime assert type_of(gamma_mlp1).dtype == DType.float16
        comptime assert type_of(gamma_moe1).rank == 1
        comptime assert type_of(gamma_moe1).dtype == DType.float16
        comptime assert type_of(gamma_post_ffn1).rank == 1
        comptime assert type_of(gamma_post_ffn1).dtype == DType.float16
        comptime assert type_of(gamma_next1).rank == 1
        comptime assert type_of(gamma_next1).dtype == DType.float16
        comptime assert type_of(layer_scalar1).rank == 1
        comptime assert type_of(layer_scalar1).dtype == DType.float16
        comptime assert type_of(qkv_w2).rank == 2
        comptime assert type_of(qkv_w2).dtype == DType.uint16
        comptime assert type_of(o_w2).rank == 2
        comptime assert type_of(o_w2).dtype == DType.uint16
        comptime assert type_of(q_gamma2).rank == 1
        comptime assert type_of(q_gamma2).dtype == DType.float16
        comptime assert type_of(k_gamma2).rank == 1
        comptime assert type_of(k_gamma2).dtype == DType.float16
        comptime assert type_of(gamma_post_attn2).rank == 1
        comptime assert type_of(gamma_post_attn2).dtype == DType.float16
        comptime assert type_of(gamma_pre_ffn2).rank == 1
        comptime assert type_of(gamma_pre_ffn2).dtype == DType.float16
        comptime assert type_of(gamma_pre_expert2).rank == 1
        comptime assert type_of(gamma_pre_expert2).dtype == DType.float16
        comptime assert type_of(router_scale2).rank == 1
        comptime assert type_of(router_scale2).dtype == DType.float16
        comptime assert type_of(router_w2).rank == 2
        comptime assert type_of(router_w2).dtype == DType.float16
        comptime assert type_of(per_expert_scale2).rank == 1
        comptime assert type_of(per_expert_scale2).dtype == DType.float16
        comptime assert type_of(w_shared_gate_up2).rank == 2
        comptime assert type_of(w_shared_gate_up2).dtype == DType.uint16
        comptime assert type_of(w_shared_down2).rank == 2
        comptime assert type_of(w_shared_down2).dtype == DType.uint16
        comptime assert type_of(w_gate_up2).rank == 3
        comptime assert type_of(w_gate_up2).dtype == DType.uint16
        comptime assert type_of(w_down2).rank == 3
        comptime assert type_of(w_down2).dtype == DType.uint16
        comptime assert type_of(gamma_mlp2).rank == 1
        comptime assert type_of(gamma_mlp2).dtype == DType.float16
        comptime assert type_of(gamma_moe2).rank == 1
        comptime assert type_of(gamma_moe2).dtype == DType.float16
        comptime assert type_of(gamma_post_ffn2).rank == 1
        comptime assert type_of(gamma_post_ffn2).dtype == DType.float16
        comptime assert type_of(gamma_next2).rank == 1
        comptime assert type_of(gamma_next2).dtype == DType.float16
        comptime assert type_of(layer_scalar2).rank == 1
        comptime assert type_of(layer_scalar2).dtype == DType.float16
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "gemma4_moe_layer_group: unsupported target ",
                ctx.target.device_kind_label(),
            )
        var kv_dims_l = StaticTuple[Int, 4](
            Int(kv_blocks_l.shape()[2].value()),
            Int(kv_blocks_l.shape()[3].value()),
            Int(kv_blocks_l.shape()[4].value()),
            Int(kv_blocks_l.shape()[5].value()),
        )
        var kv_dims_g = StaticTuple[Int, 4](
            Int(kv_blocks_g.shape()[2].value()),
            Int(kv_blocks_g.shape()[3].value()),
            Int(kv_blocks_g.shape()[4].value()),
            Int(kv_blocks_g.shape()[5].value()),
        )
        # The caches' arguments: the pools' pointers, or in deferred mode
        # the `DeferredBuffer`s covering them, unmapped by the launch.
        var blocks_l_ptr = (
            kv_blocks_l.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
        )
        var blocks_g_ptr = (
            kv_blocks_g.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
        )
        var kv_blocks_l_arg: KVCacheArg[DType.float16, deferred_kv]
        var kv_blocks_g_arg: KVCacheArg[DType.float16, deferred_kv]
        comptime if deferred_kv:
            kv_blocks_l_arg = deferred_kv_blocks(
                kv_blocks_l.to_tile_tensor[DType.float16]()
            )
            kv_blocks_g_arg = deferred_kv_blocks(
                kv_blocks_g.to_tile_tensor[DType.float16]()
            )
        else:
            kv_blocks_l_arg = blocks_l_ptr
            kv_blocks_g_arg = blocks_g_ptr
        var lut_l_ptr = (
            kv_lookup_table_l.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var lut_g_ptr = (
            kv_lookup_table_g.to_tile_tensor[DType.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var scales_l_stand_in: Pointer[Float16, MutUnsafeAnyOrigin]
        var scales_g_stand_in: Pointer[Float16, MutUnsafeAnyOrigin]
        comptime if deferred_kv or dma_kv:
            scales_l_stand_in = lut_l_ptr.unsafe_bitcast[Float16]()
            scales_g_stand_in = lut_g_ptr.unsafe_bitcast[Float16]()
        else:
            scales_l_stand_in = blocks_l_ptr
            scales_g_stand_in = blocks_g_ptr
        _layer_group_execute[
            cache_is_int8=False,
            kinds=kinds,
            local_n_heads=local_n_heads,
            local_head_dim=local_head_dim,
            local_n_kv_heads=local_n_kv_heads,
            local_interleaved=local_interleaved,
            local_k_eq_v=local_k_eq_v,
            local_window_size=local_window_size,
            global_n_heads=global_n_heads,
            global_head_dim=global_head_dim,
            global_n_kv_heads=global_n_kv_heads,
            global_interleaved=global_interleaved,
            global_k_eq_v=global_k_eq_v,
            global_window_size=global_window_size,
            page_size=page_size,
            eps_recip=eps_recip,
            num_experts=num_experts,
            top_k=top_k,
            inter=inter,
            eps_post_attn=eps_post_attn,
            eps_pre_ffn=eps_pre_ffn,
            eps_pre_expert=eps_pre_expert,
            eps_gate=eps_gate,
            root=root,
            eps_mlp=eps_mlp,
            eps_moe=eps_moe,
            eps_post_ffn=eps_post_ffn,
            eps_next=eps_next,
            next_norm=next_norm,
            eps_in=eps_in,
            pre_norm=pre_norm,
            loss_scale_recip_shared=loss_scale_recip_shared,
            loss_scale_recip_moe=loss_scale_recip_moe,
            rank_id=rank_id,
            num_ranks=num_ranks,
            deferred_kv=deferred_kv,
            dma_kv=dma_kv,
        ](
            "gemma4_moe_layer_group",
            attn_out.to_tile_tensor[DType.float16](),
            qkv_out.to_tile_tensor[DType.float16](),
            xq_out.to_tile_tensor[DType.float16](),
            heads_out.to_tile_tensor[DType.float16](),
            c.to_tile_tensor[DType.float16](),
            residual_out.to_tile_tensor[DType.float16](),
            mlp_in.to_tile_tensor[DType.float16](),
            expert_in.to_tile_tensor[DType.float16](),
            router_idx0.to_tile_tensor[DType.int32](),
            router_idx1.to_tile_tensor[DType.int32](),
            router_idx2.to_tile_tensor[DType.int32](),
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
            input_row_offsets.to_tile_tensor[DType.uint32](),
            residual.to_tile_tensor[DType.float16](),
            gamma_in.to_tile_tensor[DType.float16](),
            freqs_cis_l.to_tile_tensor[DType.float16](),
            kv_blocks_l_arg,
            kv_dims_l,
            cache_lengths_l.to_tile_tensor[DType.uint32](),
            kv_lookup_table_l.to_tile_tensor[DType.uint32](),
            # No scale operand on the fp16 path; a live buffer stands in as
            # the never-read operand, as the attention composite does: the
            # caches in pointer mode, the lookup tables in deferred mode,
            # where the caches themselves must stay unmapped.
            scales_l_stand_in,
            scale_l,
            freqs_cis_g.to_tile_tensor[DType.float16](),
            kv_blocks_g_arg,
            kv_dims_g,
            cache_lengths_g.to_tile_tensor[DType.uint32](),
            kv_lookup_table_g.to_tile_tensor[DType.uint32](),
            scales_g_stand_in,
            scale_g,
            qkv_w0.to_tile_tensor[DType.uint16](),
            o_w0.to_tile_tensor[DType.uint16](),
            q_gamma0.to_tile_tensor[DType.float16](),
            k_gamma0.to_tile_tensor[DType.float16](),
            layer_idx0,
            gamma_post_attn0.to_tile_tensor[DType.float16](),
            gamma_pre_ffn0.to_tile_tensor[DType.float16](),
            gamma_pre_expert0.to_tile_tensor[DType.float16](),
            router_scale0.to_tile_tensor[DType.float16](),
            router_w0.to_tile_tensor[DType.float16](),
            per_expert_scale0.to_tile_tensor[DType.float16](),
            w_shared_gate_up0.to_tile_tensor[DType.uint16](),
            w_shared_down0.to_tile_tensor[DType.uint16](),
            w_gate_up0.to_tile_tensor[DType.uint16](),
            w_down0.to_tile_tensor[DType.uint16](),
            gamma_mlp0.to_tile_tensor[DType.float16](),
            gamma_moe0.to_tile_tensor[DType.float16](),
            gamma_post_ffn0.to_tile_tensor[DType.float16](),
            gamma_next0.to_tile_tensor[DType.float16](),
            layer_scalar0.to_tile_tensor[DType.float16](),
            qkv_w1.to_tile_tensor[DType.uint16](),
            o_w1.to_tile_tensor[DType.uint16](),
            q_gamma1.to_tile_tensor[DType.float16](),
            k_gamma1.to_tile_tensor[DType.float16](),
            layer_idx1,
            gamma_post_attn1.to_tile_tensor[DType.float16](),
            gamma_pre_ffn1.to_tile_tensor[DType.float16](),
            gamma_pre_expert1.to_tile_tensor[DType.float16](),
            router_scale1.to_tile_tensor[DType.float16](),
            router_w1.to_tile_tensor[DType.float16](),
            per_expert_scale1.to_tile_tensor[DType.float16](),
            w_shared_gate_up1.to_tile_tensor[DType.uint16](),
            w_shared_down1.to_tile_tensor[DType.uint16](),
            w_gate_up1.to_tile_tensor[DType.uint16](),
            w_down1.to_tile_tensor[DType.uint16](),
            gamma_mlp1.to_tile_tensor[DType.float16](),
            gamma_moe1.to_tile_tensor[DType.float16](),
            gamma_post_ffn1.to_tile_tensor[DType.float16](),
            gamma_next1.to_tile_tensor[DType.float16](),
            layer_scalar1.to_tile_tensor[DType.float16](),
            qkv_w2.to_tile_tensor[DType.uint16](),
            o_w2.to_tile_tensor[DType.uint16](),
            q_gamma2.to_tile_tensor[DType.float16](),
            k_gamma2.to_tile_tensor[DType.float16](),
            layer_idx2,
            gamma_post_attn2.to_tile_tensor[DType.float16](),
            gamma_pre_ffn2.to_tile_tensor[DType.float16](),
            gamma_pre_expert2.to_tile_tensor[DType.float16](),
            router_scale2.to_tile_tensor[DType.float16](),
            router_w2.to_tile_tensor[DType.float16](),
            per_expert_scale2.to_tile_tensor[DType.float16](),
            w_shared_gate_up2.to_tile_tensor[DType.uint16](),
            w_shared_down2.to_tile_tensor[DType.uint16](),
            w_gate_up2.to_tile_tensor[DType.uint16](),
            w_down2.to_tile_tensor[DType.uint16](),
            gamma_mlp2.to_tile_tensor[DType.float16](),
            gamma_moe2.to_tile_tensor[DType.float16](),
            gamma_post_ffn2.to_tile_tensor[DType.float16](),
            gamma_next2.to_tile_tensor[DType.float16](),
            layer_scalar2.to_tile_tensor[DType.float16](),
            moe_dim_scalar,
            ctx,
        )


@extensibility.register("moe.gemma4_moe_layer_group.mxint8", DRAGONFLY)
struct Gemma4MoeLayerGroupMxint8:
    """`moe.gemma4_moe_layer_group` over a per-block MXINT8 int8
    KV cache: each kind's paged `kv_scales` follows its page table."""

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
        router_idx0: Some[Output & Tensor],
        router_idx1: Some[Output & Tensor],
        router_idx2: Some[Output & Tensor],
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
        input_row_offsets: Some[Input & Tensor],
        residual: Some[Input & Tensor],
        gamma_in: Some[Input & Tensor],
        freqs_cis_l: Some[Input & Tensor],
        kv_blocks_l: Some[MutableInput & Tensor],
        cache_lengths_l: Some[Input & Tensor],
        kv_lookup_table_l: Some[Input & Tensor],
        kv_scales_l: Some[MutableInput & Tensor],
        scale_l: Float32,
        freqs_cis_g: Some[Input & Tensor],
        kv_blocks_g: Some[MutableInput & Tensor],
        cache_lengths_g: Some[Input & Tensor],
        kv_lookup_table_g: Some[Input & Tensor],
        kv_scales_g: Some[MutableInput & Tensor],
        scale_g: Float32,
        qkv_w0: Some[Input & Tensor],
        o_w0: Some[Input & Tensor],
        q_gamma0: Some[Input & Tensor],
        k_gamma0: Some[Input & Tensor],
        layer_idx0: UInt32,
        gamma_post_attn0: Some[Input & Tensor],
        gamma_pre_ffn0: Some[Input & Tensor],
        gamma_pre_expert0: Some[Input & Tensor],
        router_scale0: Some[Input & Tensor],
        router_w0: Some[Input & Tensor],
        per_expert_scale0: Some[Input & Tensor],
        w_shared_gate_up0: Some[Input & Tensor],
        w_shared_down0: Some[Input & Tensor],
        w_gate_up0: Some[Input & Tensor],
        w_down0: Some[Input & Tensor],
        gamma_mlp0: Some[Input & Tensor],
        gamma_moe0: Some[Input & Tensor],
        gamma_post_ffn0: Some[Input & Tensor],
        gamma_next0: Some[Input & Tensor],
        layer_scalar0: Some[Input & Tensor],
        qkv_w1: Some[Input & Tensor],
        o_w1: Some[Input & Tensor],
        q_gamma1: Some[Input & Tensor],
        k_gamma1: Some[Input & Tensor],
        layer_idx1: UInt32,
        gamma_post_attn1: Some[Input & Tensor],
        gamma_pre_ffn1: Some[Input & Tensor],
        gamma_pre_expert1: Some[Input & Tensor],
        router_scale1: Some[Input & Tensor],
        router_w1: Some[Input & Tensor],
        per_expert_scale1: Some[Input & Tensor],
        w_shared_gate_up1: Some[Input & Tensor],
        w_shared_down1: Some[Input & Tensor],
        w_gate_up1: Some[Input & Tensor],
        w_down1: Some[Input & Tensor],
        gamma_mlp1: Some[Input & Tensor],
        gamma_moe1: Some[Input & Tensor],
        gamma_post_ffn1: Some[Input & Tensor],
        gamma_next1: Some[Input & Tensor],
        layer_scalar1: Some[Input & Tensor],
        qkv_w2: Some[Input & Tensor],
        o_w2: Some[Input & Tensor],
        q_gamma2: Some[Input & Tensor],
        k_gamma2: Some[Input & Tensor],
        layer_idx2: UInt32,
        gamma_post_attn2: Some[Input & Tensor],
        gamma_pre_ffn2: Some[Input & Tensor],
        gamma_pre_expert2: Some[Input & Tensor],
        router_scale2: Some[Input & Tensor],
        router_w2: Some[Input & Tensor],
        per_expert_scale2: Some[Input & Tensor],
        w_shared_gate_up2: Some[Input & Tensor],
        w_shared_down2: Some[Input & Tensor],
        w_gate_up2: Some[Input & Tensor],
        w_down2: Some[Input & Tensor],
        gamma_mlp2: Some[Input & Tensor],
        gamma_moe2: Some[Input & Tensor],
        gamma_post_ffn2: Some[Input & Tensor],
        gamma_next2: Some[Input & Tensor],
        layer_scalar2: Some[Input & Tensor],
        moe_dim_scalar: UInt32,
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
        comptime assert conforms_to(type_of(router_idx0), TileTensorable)
        comptime assert conforms_to(type_of(router_idx1), TileTensorable)
        comptime assert conforms_to(type_of(router_idx2), TileTensorable)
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
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(residual), TileTensorable)
        comptime assert conforms_to(type_of(gamma_in), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis_l), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks_l), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths_l), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table_l), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales_l), TileTensorable)
        comptime assert conforms_to(type_of(freqs_cis_g), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks_g), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths_g), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table_g), TileTensorable)
        comptime assert conforms_to(type_of(kv_scales_g), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w0), TileTensorable)
        comptime assert conforms_to(type_of(o_w0), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma0), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_expert0), TileTensorable)
        comptime assert conforms_to(type_of(router_scale0), TileTensorable)
        comptime assert conforms_to(type_of(router_w0), TileTensorable)
        comptime assert conforms_to(type_of(per_expert_scale0), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_gate_up0), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_down0), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up0), TileTensorable)
        comptime assert conforms_to(type_of(w_down0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_mlp0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_moe0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_ffn0), TileTensorable)
        comptime assert conforms_to(type_of(gamma_next0), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar0), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w1), TileTensorable)
        comptime assert conforms_to(type_of(o_w1), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma1), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_expert1), TileTensorable)
        comptime assert conforms_to(type_of(router_scale1), TileTensorable)
        comptime assert conforms_to(type_of(router_w1), TileTensorable)
        comptime assert conforms_to(type_of(per_expert_scale1), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_gate_up1), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_down1), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up1), TileTensorable)
        comptime assert conforms_to(type_of(w_down1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_mlp1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_moe1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_ffn1), TileTensorable)
        comptime assert conforms_to(type_of(gamma_next1), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar1), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w2), TileTensorable)
        comptime assert conforms_to(type_of(o_w2), TileTensorable)
        comptime assert conforms_to(type_of(q_gamma2), TileTensorable)
        comptime assert conforms_to(type_of(k_gamma2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_attn2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_ffn2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_pre_expert2), TileTensorable)
        comptime assert conforms_to(type_of(router_scale2), TileTensorable)
        comptime assert conforms_to(type_of(router_w2), TileTensorable)
        comptime assert conforms_to(type_of(per_expert_scale2), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_gate_up2), TileTensorable)
        comptime assert conforms_to(type_of(w_shared_down2), TileTensorable)
        comptime assert conforms_to(type_of(w_gate_up2), TileTensorable)
        comptime assert conforms_to(type_of(w_down2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_mlp2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_moe2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_post_ffn2), TileTensorable)
        comptime assert conforms_to(type_of(gamma_next2), TileTensorable)
        comptime assert conforms_to(type_of(layer_scalar2), TileTensorable)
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
        comptime assert type_of(router_idx0).rank == 2
        comptime assert type_of(router_idx0).dtype == DType.int32
        comptime assert type_of(router_idx1).rank == 2
        comptime assert type_of(router_idx1).dtype == DType.int32
        comptime assert type_of(router_idx2).rank == 2
        comptime assert type_of(router_idx2).dtype == DType.int32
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
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(residual).rank == 2
        comptime assert type_of(residual).dtype == DType.float16
        comptime assert type_of(gamma_in).rank == 1
        comptime assert type_of(gamma_in).dtype == DType.float16
        comptime assert type_of(freqs_cis_l).rank == 2
        comptime assert type_of(freqs_cis_l).dtype == DType.float16
        comptime assert type_of(kv_blocks_l).rank == 6
        comptime assert type_of(kv_blocks_l).dtype == DType.int8
        comptime assert type_of(cache_lengths_l).rank == 1
        comptime assert type_of(cache_lengths_l).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table_l).rank == 2
        comptime assert type_of(kv_lookup_table_l).dtype == DType.uint32
        comptime assert type_of(kv_scales_l).rank == 6
        comptime assert type_of(kv_scales_l).dtype == DType.float16
        comptime assert type_of(freqs_cis_g).rank == 2
        comptime assert type_of(freqs_cis_g).dtype == DType.float16
        comptime assert type_of(kv_blocks_g).rank == 6
        comptime assert type_of(kv_blocks_g).dtype == DType.int8
        comptime assert type_of(cache_lengths_g).rank == 1
        comptime assert type_of(cache_lengths_g).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table_g).rank == 2
        comptime assert type_of(kv_lookup_table_g).dtype == DType.uint32
        comptime assert type_of(kv_scales_g).rank == 6
        comptime assert type_of(kv_scales_g).dtype == DType.float16
        comptime assert type_of(qkv_w0).rank == 2
        comptime assert type_of(qkv_w0).dtype == DType.uint16
        comptime assert type_of(o_w0).rank == 2
        comptime assert type_of(o_w0).dtype == DType.uint16
        comptime assert type_of(q_gamma0).rank == 1
        comptime assert type_of(q_gamma0).dtype == DType.float16
        comptime assert type_of(k_gamma0).rank == 1
        comptime assert type_of(k_gamma0).dtype == DType.float16
        comptime assert type_of(gamma_post_attn0).rank == 1
        comptime assert type_of(gamma_post_attn0).dtype == DType.float16
        comptime assert type_of(gamma_pre_ffn0).rank == 1
        comptime assert type_of(gamma_pre_ffn0).dtype == DType.float16
        comptime assert type_of(gamma_pre_expert0).rank == 1
        comptime assert type_of(gamma_pre_expert0).dtype == DType.float16
        comptime assert type_of(router_scale0).rank == 1
        comptime assert type_of(router_scale0).dtype == DType.float16
        comptime assert type_of(router_w0).rank == 2
        comptime assert type_of(router_w0).dtype == DType.float16
        comptime assert type_of(per_expert_scale0).rank == 1
        comptime assert type_of(per_expert_scale0).dtype == DType.float16
        comptime assert type_of(w_shared_gate_up0).rank == 2
        comptime assert type_of(w_shared_gate_up0).dtype == DType.uint16
        comptime assert type_of(w_shared_down0).rank == 2
        comptime assert type_of(w_shared_down0).dtype == DType.uint16
        comptime assert type_of(w_gate_up0).rank == 3
        comptime assert type_of(w_gate_up0).dtype == DType.uint16
        comptime assert type_of(w_down0).rank == 3
        comptime assert type_of(w_down0).dtype == DType.uint16
        comptime assert type_of(gamma_mlp0).rank == 1
        comptime assert type_of(gamma_mlp0).dtype == DType.float16
        comptime assert type_of(gamma_moe0).rank == 1
        comptime assert type_of(gamma_moe0).dtype == DType.float16
        comptime assert type_of(gamma_post_ffn0).rank == 1
        comptime assert type_of(gamma_post_ffn0).dtype == DType.float16
        comptime assert type_of(gamma_next0).rank == 1
        comptime assert type_of(gamma_next0).dtype == DType.float16
        comptime assert type_of(layer_scalar0).rank == 1
        comptime assert type_of(layer_scalar0).dtype == DType.float16
        comptime assert type_of(qkv_w1).rank == 2
        comptime assert type_of(qkv_w1).dtype == DType.uint16
        comptime assert type_of(o_w1).rank == 2
        comptime assert type_of(o_w1).dtype == DType.uint16
        comptime assert type_of(q_gamma1).rank == 1
        comptime assert type_of(q_gamma1).dtype == DType.float16
        comptime assert type_of(k_gamma1).rank == 1
        comptime assert type_of(k_gamma1).dtype == DType.float16
        comptime assert type_of(gamma_post_attn1).rank == 1
        comptime assert type_of(gamma_post_attn1).dtype == DType.float16
        comptime assert type_of(gamma_pre_ffn1).rank == 1
        comptime assert type_of(gamma_pre_ffn1).dtype == DType.float16
        comptime assert type_of(gamma_pre_expert1).rank == 1
        comptime assert type_of(gamma_pre_expert1).dtype == DType.float16
        comptime assert type_of(router_scale1).rank == 1
        comptime assert type_of(router_scale1).dtype == DType.float16
        comptime assert type_of(router_w1).rank == 2
        comptime assert type_of(router_w1).dtype == DType.float16
        comptime assert type_of(per_expert_scale1).rank == 1
        comptime assert type_of(per_expert_scale1).dtype == DType.float16
        comptime assert type_of(w_shared_gate_up1).rank == 2
        comptime assert type_of(w_shared_gate_up1).dtype == DType.uint16
        comptime assert type_of(w_shared_down1).rank == 2
        comptime assert type_of(w_shared_down1).dtype == DType.uint16
        comptime assert type_of(w_gate_up1).rank == 3
        comptime assert type_of(w_gate_up1).dtype == DType.uint16
        comptime assert type_of(w_down1).rank == 3
        comptime assert type_of(w_down1).dtype == DType.uint16
        comptime assert type_of(gamma_mlp1).rank == 1
        comptime assert type_of(gamma_mlp1).dtype == DType.float16
        comptime assert type_of(gamma_moe1).rank == 1
        comptime assert type_of(gamma_moe1).dtype == DType.float16
        comptime assert type_of(gamma_post_ffn1).rank == 1
        comptime assert type_of(gamma_post_ffn1).dtype == DType.float16
        comptime assert type_of(gamma_next1).rank == 1
        comptime assert type_of(gamma_next1).dtype == DType.float16
        comptime assert type_of(layer_scalar1).rank == 1
        comptime assert type_of(layer_scalar1).dtype == DType.float16
        comptime assert type_of(qkv_w2).rank == 2
        comptime assert type_of(qkv_w2).dtype == DType.uint16
        comptime assert type_of(o_w2).rank == 2
        comptime assert type_of(o_w2).dtype == DType.uint16
        comptime assert type_of(q_gamma2).rank == 1
        comptime assert type_of(q_gamma2).dtype == DType.float16
        comptime assert type_of(k_gamma2).rank == 1
        comptime assert type_of(k_gamma2).dtype == DType.float16
        comptime assert type_of(gamma_post_attn2).rank == 1
        comptime assert type_of(gamma_post_attn2).dtype == DType.float16
        comptime assert type_of(gamma_pre_ffn2).rank == 1
        comptime assert type_of(gamma_pre_ffn2).dtype == DType.float16
        comptime assert type_of(gamma_pre_expert2).rank == 1
        comptime assert type_of(gamma_pre_expert2).dtype == DType.float16
        comptime assert type_of(router_scale2).rank == 1
        comptime assert type_of(router_scale2).dtype == DType.float16
        comptime assert type_of(router_w2).rank == 2
        comptime assert type_of(router_w2).dtype == DType.float16
        comptime assert type_of(per_expert_scale2).rank == 1
        comptime assert type_of(per_expert_scale2).dtype == DType.float16
        comptime assert type_of(w_shared_gate_up2).rank == 2
        comptime assert type_of(w_shared_gate_up2).dtype == DType.uint16
        comptime assert type_of(w_shared_down2).rank == 2
        comptime assert type_of(w_shared_down2).dtype == DType.uint16
        comptime assert type_of(w_gate_up2).rank == 3
        comptime assert type_of(w_gate_up2).dtype == DType.uint16
        comptime assert type_of(w_down2).rank == 3
        comptime assert type_of(w_down2).dtype == DType.uint16
        comptime assert type_of(gamma_mlp2).rank == 1
        comptime assert type_of(gamma_mlp2).dtype == DType.float16
        comptime assert type_of(gamma_moe2).rank == 1
        comptime assert type_of(gamma_moe2).dtype == DType.float16
        comptime assert type_of(gamma_post_ffn2).rank == 1
        comptime assert type_of(gamma_post_ffn2).dtype == DType.float16
        comptime assert type_of(gamma_next2).rank == 1
        comptime assert type_of(gamma_next2).dtype == DType.float16
        comptime assert type_of(layer_scalar2).rank == 1
        comptime assert type_of(layer_scalar2).dtype == DType.float16
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "gemma4_moe_layer_group.mxint8: unsupported target ",
                ctx.target.device_kind_label(),
            )
        var kv_dims_l = StaticTuple[Int, 4](
            Int(kv_blocks_l.shape()[2].value()),
            Int(kv_blocks_l.shape()[3].value()),
            Int(kv_blocks_l.shape()[4].value()),
            Int(kv_blocks_l.shape()[5].value()),
        )
        var kv_dims_g = StaticTuple[Int, 4](
            Int(kv_blocks_g.shape()[2].value()),
            Int(kv_blocks_g.shape()[3].value()),
            Int(kv_blocks_g.shape()[4].value()),
            Int(kv_blocks_g.shape()[5].value()),
        )
        _layer_group_execute[
            cache_is_int8=True,
            kinds=kinds,
            local_n_heads=local_n_heads,
            local_head_dim=local_head_dim,
            local_n_kv_heads=local_n_kv_heads,
            local_interleaved=local_interleaved,
            local_k_eq_v=local_k_eq_v,
            local_window_size=local_window_size,
            global_n_heads=global_n_heads,
            global_head_dim=global_head_dim,
            global_n_kv_heads=global_n_kv_heads,
            global_interleaved=global_interleaved,
            global_k_eq_v=global_k_eq_v,
            global_window_size=global_window_size,
            page_size=page_size,
            eps_recip=eps_recip,
            num_experts=num_experts,
            top_k=top_k,
            inter=inter,
            eps_post_attn=eps_post_attn,
            eps_pre_ffn=eps_pre_ffn,
            eps_pre_expert=eps_pre_expert,
            eps_gate=eps_gate,
            root=root,
            eps_mlp=eps_mlp,
            eps_moe=eps_moe,
            eps_post_ffn=eps_post_ffn,
            eps_next=eps_next,
            next_norm=next_norm,
            eps_in=eps_in,
            pre_norm=pre_norm,
            loss_scale_recip_shared=loss_scale_recip_shared,
            loss_scale_recip_moe=loss_scale_recip_moe,
            rank_id=rank_id,
            num_ranks=num_ranks,
        ](
            "gemma4_moe_layer_group.mxint8",
            attn_out.to_tile_tensor[DType.float16](),
            qkv_out.to_tile_tensor[DType.float16](),
            xq_out.to_tile_tensor[DType.float16](),
            heads_out.to_tile_tensor[DType.float16](),
            c.to_tile_tensor[DType.float16](),
            residual_out.to_tile_tensor[DType.float16](),
            mlp_in.to_tile_tensor[DType.float16](),
            expert_in.to_tile_tensor[DType.float16](),
            router_idx0.to_tile_tensor[DType.int32](),
            router_idx1.to_tile_tensor[DType.int32](),
            router_idx2.to_tile_tensor[DType.int32](),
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
            input_row_offsets.to_tile_tensor[DType.uint32](),
            residual.to_tile_tensor[DType.float16](),
            gamma_in.to_tile_tensor[DType.float16](),
            freqs_cis_l.to_tile_tensor[DType.float16](),
            kv_blocks_l.to_tile_tensor[DType.int8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[.float16]](),
            kv_dims_l,
            cache_lengths_l.to_tile_tensor[DType.uint32](),
            kv_lookup_table_l.to_tile_tensor[DType.uint32](),
            kv_scales_l.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            scale_l,
            freqs_cis_g.to_tile_tensor[DType.float16](),
            kv_blocks_g.to_tile_tensor[DType.int8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Scalar[.float16]](),
            kv_dims_g,
            cache_lengths_g.to_tile_tensor[DType.uint32](),
            kv_lookup_table_g.to_tile_tensor[DType.uint32](),
            kv_scales_g.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            scale_g,
            qkv_w0.to_tile_tensor[DType.uint16](),
            o_w0.to_tile_tensor[DType.uint16](),
            q_gamma0.to_tile_tensor[DType.float16](),
            k_gamma0.to_tile_tensor[DType.float16](),
            layer_idx0,
            gamma_post_attn0.to_tile_tensor[DType.float16](),
            gamma_pre_ffn0.to_tile_tensor[DType.float16](),
            gamma_pre_expert0.to_tile_tensor[DType.float16](),
            router_scale0.to_tile_tensor[DType.float16](),
            router_w0.to_tile_tensor[DType.float16](),
            per_expert_scale0.to_tile_tensor[DType.float16](),
            w_shared_gate_up0.to_tile_tensor[DType.uint16](),
            w_shared_down0.to_tile_tensor[DType.uint16](),
            w_gate_up0.to_tile_tensor[DType.uint16](),
            w_down0.to_tile_tensor[DType.uint16](),
            gamma_mlp0.to_tile_tensor[DType.float16](),
            gamma_moe0.to_tile_tensor[DType.float16](),
            gamma_post_ffn0.to_tile_tensor[DType.float16](),
            gamma_next0.to_tile_tensor[DType.float16](),
            layer_scalar0.to_tile_tensor[DType.float16](),
            qkv_w1.to_tile_tensor[DType.uint16](),
            o_w1.to_tile_tensor[DType.uint16](),
            q_gamma1.to_tile_tensor[DType.float16](),
            k_gamma1.to_tile_tensor[DType.float16](),
            layer_idx1,
            gamma_post_attn1.to_tile_tensor[DType.float16](),
            gamma_pre_ffn1.to_tile_tensor[DType.float16](),
            gamma_pre_expert1.to_tile_tensor[DType.float16](),
            router_scale1.to_tile_tensor[DType.float16](),
            router_w1.to_tile_tensor[DType.float16](),
            per_expert_scale1.to_tile_tensor[DType.float16](),
            w_shared_gate_up1.to_tile_tensor[DType.uint16](),
            w_shared_down1.to_tile_tensor[DType.uint16](),
            w_gate_up1.to_tile_tensor[DType.uint16](),
            w_down1.to_tile_tensor[DType.uint16](),
            gamma_mlp1.to_tile_tensor[DType.float16](),
            gamma_moe1.to_tile_tensor[DType.float16](),
            gamma_post_ffn1.to_tile_tensor[DType.float16](),
            gamma_next1.to_tile_tensor[DType.float16](),
            layer_scalar1.to_tile_tensor[DType.float16](),
            qkv_w2.to_tile_tensor[DType.uint16](),
            o_w2.to_tile_tensor[DType.uint16](),
            q_gamma2.to_tile_tensor[DType.float16](),
            k_gamma2.to_tile_tensor[DType.float16](),
            layer_idx2,
            gamma_post_attn2.to_tile_tensor[DType.float16](),
            gamma_pre_ffn2.to_tile_tensor[DType.float16](),
            gamma_pre_expert2.to_tile_tensor[DType.float16](),
            router_scale2.to_tile_tensor[DType.float16](),
            router_w2.to_tile_tensor[DType.float16](),
            per_expert_scale2.to_tile_tensor[DType.float16](),
            w_shared_gate_up2.to_tile_tensor[DType.uint16](),
            w_shared_down2.to_tile_tensor[DType.uint16](),
            w_gate_up2.to_tile_tensor[DType.uint16](),
            w_down2.to_tile_tensor[DType.uint16](),
            gamma_mlp2.to_tile_tensor[DType.float16](),
            gamma_moe2.to_tile_tensor[DType.float16](),
            gamma_post_ffn2.to_tile_tensor[DType.float16](),
            gamma_next2.to_tile_tensor[DType.float16](),
            layer_scalar2.to_tile_tensor[DType.float16](),
            moe_dim_scalar,
            ctx,
        )
