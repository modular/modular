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
"""`attention.glm53_kda_layer[.dense]`: a GLM-5.3-Flash KDA decoder layer
as one launch, for decode and prefill.

Target: AI100 (aic100); compiles for AI200 (aic200), gated off at run time
until a device passes. Cores, HVX threads and VTCM come from the target.

`layers/decoder.py` builds the layer from 19 launches (MoE feed-forward) or
22 (dense feed-forward) per device: two mHC mappings, two input norms, eight
fp16 projection GEMVs, `attention.glm53.kda.decode_core`, `o_proj`, the feed-forward
(`moe.glm53.decode`, or three MXFP8 GEMVs around the clamped SwiGLU), two
all-reduces and two mHC write-backs. This op runs the same stage bodies in
the same order in one launch (each stage's own `@inline(.never)` function,
see `layer_common`). The partial sums are all-reduced in place by the qshmem
push collective on core 0's HVX threads, `n_ranks` ranks; the op's scratch is
one DDR arena the host allocates.

A step of one token runs the decode stages above. A step of more tokens runs
the multi-token bodies in the same order and one launch: HMX GEMMs for
the projections (`gemm_fp16_stage`), the fused conv, the chunked delta rule and
the gated norm over the whole ragged batch, and the MoE (or dense) prefill
bodies; the all-reduce runs once per slot-sized piece of the payload. The host
picks the entry on the token count: the prefill bodies are their own kernel
(`glm53_kda_layer_prefill_kernel`), because the device's per-launch preparation
grows with the loaded image and a decode launch must not pay for prefill code.
A step of several sequences of one token each (a decode step of a batch) is no
prefill: its own entry (`glm53_kda_layer_rows_kernel`) runs the decode stages
over the rows, every row bit-identical to its sequence decoded alone.

A barrier separates two stages where the later one reads what another core
wrote; the GEMVs that share an input and write distinct outputs run with none
between them.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from std.math import align_up, ceildiv, sqrt
from std.memory import bitcast
from std.utils import StaticTuple

from max.gpu.host import DeviceContext
from qaic_std.target import (
    dma_thread_id,
    is_aic100,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)

from .._device import DRAGONFLY
from ..attention.mha_ragged_paged import _FA_PAGED_MAX_BATCH
from ..gemv import gemv_kernel
from ..gemv_mxfp6 import _TILE_ROWS
from ..gemv_mxfp8 import gemv_mxfp8_kernel
from ..qshmem_allreduce import (
    QSHMEM_ALLREDUCE_MAX_ELEMS,
    _ar_require_pow2,
)
from ..utils import DRAGONFLY_NUM_CORES, global_barrier
from .common import DMA_THREAD, NUM_COMPUTE_THREADS
from .kda_chunk import kda_chunk_body
from .kda_conv import kda_conv1d_fused_body
from .kda_decode_core import kda_decode_core_body
from .kda_gated_norm import kda_gated_norm_body
from .layer_common import (
    PREFILL_ROWS,
    SCRATCH_ALIGN,
    F16Ptr,
    F32Ptr,
    U8Ptr,
    U32Ptr,
    Scratch,
    allreduce_begin,
    allreduce_end,
    allreduce_phase,
    core_barrier,
    hvx_global_barrier,
    enqueue_layer,
    layer_ptr,
    gemm_fp16_stage,
    gemv_mxfp8_rows,
    gemv_rows,
    max_b_scratch_bytes,
    prefetch_code_first,
    prefetch_code_rest,
    prefill_allreduce_phase,
    region,
    rms_norm_stage,
    swiglu_stage,
)
from .layer_trace import (
    ST_AR_A,
    ST_AR_F,
    ST_BAR_CORE,
    ST_BAR_PROJ,
    ST_BAR_GATES,
    ST_BAR_MHC_A,
    ST_BAR_MHC_F,
    ST_BAR_NORM_A,
    ST_BAR_NORM_F,
    ST_DENSE_BAR_GATE,
    ST_DENSE_BAR_SWIGLU,
    ST_DENSE_BAR_UP,
    ST_DENSE_DOWN,
    ST_DENSE_GATE,
    ST_DENSE_SWIGLU,
    ST_DENSE_UP,
    ST_GEMV_PROJ,
    ST_GEMV_GATES,
    ST_GEMV_O,
    ST_MHC_MAP_A,
    ST_MHC_MAP_F,
    ST_NORM_A,
    ST_NORM_F,
    ST_WB_F,
    glm53_stamp,
    glm53_stamp_close,
    glm53_stamp_open,
)
from .multi_gemv import (
    glm53_multi_gemv,
    glm53_multi_gemv_resident,
    glm53_resident_copy,
    glm53_resident_copy_fits,
    glm53_resident_fits,
    glm53_resident_stream,
    layer_flag_clear,
    layer_flag_set,
    layer_flag_wait,
    resident_router_w,
    resident_wait_landed,
)
from .mhc import (
    HC_MULT,
    MIX_WIDTH,
    mhc_mapping_body,
    mhc_mapping_decode_body,
    mhc_post_comb_decode_body,
    mhc_write_back_body,
    mhc_write_back_decode_body,
    mhc_write_back_prep_body,
)
from .moe_decode import (
    glm53_moe_decode_kernel,
    glm53_moe_rows_per_pass,
    router_expert_range,
    _round_up,
)
from .moe_prefill import (
    MoePrefillScratch,
    dense_ffn_body,
    glm53_moe_prefill_body,
    glm53_moe_prefill_check,
    glm53_moe_prefill_max_rows,
)

comptime _LAYER_CORES: Int = DRAGONFLY_NUM_CORES
comptime _NPTR: Int = 36
"""Pointer arguments of `glm53_kda_layer_prefill_kernel`, in signature order."""
comptime _NINT: Int = 14
"""Integer arguments of the prefill kernel."""
comptime _DECODE_NPTR: Int = _NPTR - 1
comptime _DECODE_NINT: Int = 10
"""Arguments of `glm53_kda_layer_kernel`: the prefill kernel's without
`input_row_offsets` (pointer `_ROW_OFFSETS_PTR`) and the prefill-only
integers."""
comptime _ROW_OFFSETS_PTR: Int = 23
comptime _ROWS_NINT: Int = _DECODE_NINT + 1
"""Arguments of `glm53_kda_layer_rows_kernel`: the decode kernel's and the
row count."""


struct KdaLayerScratch:
    """The DDR arena's regions; the host sizes it and the kernel indexes it,
    both from the same dimensions."""

    var total: Int
    var attn_post: Int
    var attn_comb: Int
    var attn_mix: Int
    var attn_normed: Int
    var q: Int
    var k: Int
    var v: Int
    var f_a: Int
    var g_a: Int
    var raw_gate: Int
    var out_gate: Int
    var beta: Int
    var core: Int
    var attn_out: Int
    var mid_streams: Int
    var ffn_post: Int
    var ffn_comb: Int
    var ffn_mix: Int
    var ffn_normed: Int
    var ffn_out: Int
    var shared: Int
    var partials: Int
    var scores: Int
    var router_idx: Int
    var router_weight: Int
    var expert_start: Int
    var expert_ids: Int
    var restore: Int
    var token_order: Int
    var expert_in: Int
    var gu_shared: Int
    var gu_experts: Int
    var dense_gate: Int
    var dense_up: Int
    var dense_act: Int

    def __init__(
        out self,
        hidden: Int,
        qkv: Int,
        heads: Int,
        head_dim: Int,
        E: Int,
        top_k: Int,
        inter: Int,
        moe_dim: Int,
        moe: Bool,
    ):
        """`E == 0` for the dense feed-forward, which sizes the MoE regions
        to nothing, as `moe` sizes the dense ones."""
        var s = Scratch()
        self.attn_post = s.take(HC_MULT, 4)
        self.attn_comb = s.take(HC_MULT * HC_MULT, 4)
        self.attn_mix = s.take(MIX_WIDTH, 4)
        self.attn_normed = s.take(hidden, 2)
        self.q = s.take(qkv, 2)
        self.k = s.take(qkv, 2)
        self.v = s.take(qkv, 2)
        self.f_a = s.take(head_dim, 2)
        self.g_a = s.take(head_dim, 2)
        self.raw_gate = s.take(qkv, 2)
        self.out_gate = s.take(qkv, 2)
        self.beta = s.take(heads, 2)
        self.core = s.take(qkv, 2)
        self.attn_out = s.take(hidden, 2)
        self.mid_streams = s.take(HC_MULT * hidden, 2)
        self.ffn_post = s.take(HC_MULT, 4)
        self.ffn_comb = s.take(HC_MULT * HC_MULT, 4)
        self.ffn_mix = s.take(MIX_WIDTH, 4)
        self.ffn_normed = s.take(hidden, 2)
        self.ffn_out = s.take(hidden, 2)
        var total = top_k
        var n_shared = 2 * _round_up(inter, _TILE_ROWS)
        var n_expert = 2 * _round_up(moe_dim, _TILE_ROWS)
        var experts = E if moe else 0
        var routed = total if moe else 0
        self.shared = s.take(hidden if moe else 0, 2)
        self.partials = s.take(routed * hidden, 2)
        self.scores = s.take(experts, 4)
        self.router_idx = s.take(routed, 4)
        self.router_weight = s.take(routed, 2)
        self.expert_start = s.take(experts + 1 if moe else 0, 4)
        self.expert_ids = s.take(experts, 4)
        self.restore = s.take(routed, 4)
        self.token_order = s.take(routed, 4)
        self.expert_in = s.take(routed * hidden, 2)
        self.gu_shared = s.take(n_shared if moe else 0, 2)
        self.gu_experts = s.take(routed * n_expert, 2)
        self.dense_gate = s.take(0 if moe else inter, 2)
        self.dense_up = s.take(0 if moe else inter, 2)
        self.dense_act = s.take(0 if moe else inter, 2)
        self.total = s.bytes


comptime KDA_DECODE_MAX_ROWS: Int = _FA_PAGED_MAX_BATCH
"""Rows (sequences of one token each) one decode launch takes
(`glm53_kda_layer_rows_kernel`), the DSA layer's bound, so every layer of a
step takes the same path; a step of more rows is a prefill."""


struct KdaRowsScratch:
    """The DDR arena's regions of a decode launch of `rows` rows
    (`_kda_layer_decode_rows`): every row region of `KdaLayerScratch` `rows`
    times, and one `KdaLayerScratch` at `one_row` for the MoE, which decodes
    one row at a time."""

    var total: Int
    var attn_post: Int
    var attn_comb: Int
    var attn_collapsed: Int
    var attn_normed: Int
    var q: Int
    var k: Int
    var v: Int
    var f_a: Int
    var g_a: Int
    var raw_gate: Int
    var out_gate: Int
    var beta: Int
    var core: Int
    var attn_out: Int
    var mid_streams: Int
    var ffn_post: Int
    var ffn_comb: Int
    var ffn_collapsed: Int
    var ffn_normed: Int
    var ffn_out: Int
    var dense_gate: Int
    var dense_up: Int
    var dense_act: Int
    var one_row: Int

    def __init__(
        out self,
        rows: Int,
        hidden: Int,
        qkv: Int,
        heads: Int,
        head_dim: Int,
        E: Int,
        top_k: Int,
        inter: Int,
        moe_dim: Int,
        moe: Bool,
    ):
        var s = Scratch()
        self.attn_post = s.take(rows * HC_MULT, 4)
        self.attn_comb = s.take(rows * HC_MULT * HC_MULT, 4)
        self.attn_collapsed = s.take(rows * hidden, 2)
        self.attn_normed = s.take(rows * hidden, 2)
        self.q = s.take(rows * qkv, 2)
        self.k = s.take(rows * qkv, 2)
        self.v = s.take(rows * qkv, 2)
        self.f_a = s.take(rows * head_dim, 2)
        self.g_a = s.take(rows * head_dim, 2)
        self.raw_gate = s.take(rows * qkv, 2)
        self.out_gate = s.take(rows * qkv, 2)
        self.beta = s.take(rows * heads, 2)
        self.core = s.take(rows * qkv, 2)
        self.attn_out = s.take(rows * hidden, 2)
        self.mid_streams = s.take(rows * HC_MULT * hidden, 2)
        self.ffn_post = s.take(rows * HC_MULT, 4)
        self.ffn_comb = s.take(rows * HC_MULT * HC_MULT, 4)
        self.ffn_collapsed = s.take(rows * hidden, 2)
        self.ffn_normed = s.take(rows * hidden, 2)
        self.ffn_out = s.take(rows * hidden, 2)
        self.dense_gate = s.take(0 if moe else rows * inter, 2)
        self.dense_up = s.take(0 if moe else rows * inter, 2)
        self.dense_act = s.take(0 if moe else rows * inter, 2)
        self.one_row = s.bytes
        if moe:
            s.bytes += align_up(
                KdaLayerScratch(
                    hidden, qkv, heads, head_dim, E, top_k, inter, moe_dim, moe
                ).total,
                SCRATCH_ALIGN,
            )
        self.total = s.bytes


struct KdaPrefillScratch:
    """The prefill arena's regions for `rows` rows; the host sizes it and the
    kernel indexes it, both from the same dimensions. `bsc` is the shared B
    grid's bytes; `moe` holds `MoePrefillScratch` (MoE feed-forward) or the
    dense feed-forward's activated rows."""

    var total: Int
    var attn_post: Int
    var attn_comb: Int
    var attn_collapsed: Int
    var attn_normed: Int
    var q: Int
    var k: Int
    var v: Int
    var f_a: Int
    var g_a: Int
    var raw_gate: Int
    var out_gate: Int
    var beta: Int
    var conv_out: Int
    var core32: Int
    var core: Int
    var attn_out: Int
    var mid_streams: Int
    var ffn_post: Int
    var ffn_comb: Int
    var ffn_collapsed: Int
    var ffn_normed: Int
    var ffn_out: Int
    var b_scratch: Int
    var moe: Int

    def __init__(
        out self,
        rows: Int,
        hidden: Int,
        qkv: Int,
        heads: Int,
        head_dim: Int,
        E: Int,
        top_k: Int,
        inter: Int,
        moe_dim: Int,
        moe: Bool,
        bsc: Int,
    ):
        var s = Scratch()
        self.attn_post = s.take(rows * HC_MULT, 4)
        self.attn_comb = s.take(rows * HC_MULT * HC_MULT, 4)
        self.attn_collapsed = s.take(rows * hidden, 2)
        self.attn_normed = s.take(rows * hidden, 2)
        self.q = s.take(rows * qkv, 2)
        self.k = s.take(rows * qkv, 2)
        self.v = s.take(rows * qkv, 2)
        self.f_a = s.take(rows * head_dim, 2)
        self.g_a = s.take(rows * head_dim, 2)
        self.raw_gate = s.take(rows * qkv, 2)
        self.out_gate = s.take(rows * qkv, 2)
        self.beta = s.take(rows * heads, 2)
        self.conv_out = s.take(rows * 3 * qkv, 4)
        self.core32 = s.take(rows * qkv, 4)
        self.core = s.take(rows * qkv, 2)
        self.attn_out = s.take(rows * hidden, 2)
        self.mid_streams = s.take(rows * HC_MULT * hidden, 2)
        self.ffn_post = s.take(rows * HC_MULT, 4)
        self.ffn_comb = s.take(rows * HC_MULT * HC_MULT, 4)
        self.ffn_collapsed = s.take(rows * hidden, 2)
        self.ffn_normed = s.take(rows * hidden, 2)
        self.ffn_out = s.take(rows * hidden, 2)
        self.b_scratch = s.take(bsc, 1)
        self.moe = s.bytes
        if moe:
            s.bytes += align_up(
                MoePrefillScratch(rows, E, top_k, hidden, inter, moe_dim).total,
                SCRATCH_ALIGN,
            )
        else:
            _ = s.take(rows * inter, 2)
        self.total = s.bytes


# Inlined into its entry, like `_kda_layer_decode`: as a call it forwards ~45
# stack arguments, which the compiler copies with an HVX `vmemu` in the entry's
# prologue, and a thread without an HVX context (the DMA/HMX ones) stalls on it
# (`test_qaic_hvx_fn_attribute`).
@always_inline
def _kda_layer_prefill[
    num_cores: Int,
    moe: Bool,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_q: F16Ptr,
    w_k: F16Ptr,
    w_v: F16Ptr,
    w_f_a: F16Ptr,
    w_f_b: F16Ptr,
    w_b: F16Ptr,
    w_g_a: F16Ptr,
    w_g_b: F16Ptr,
    w_o: F16Ptr,
    conv_weight: F32Ptr,
    decay_rate: F32Ptr,
    dt_bias: F32Ptr,
    norm_weight: F32Ptr,
    conv_pool: F32Ptr,
    state_pool: F32Ptr,
    slot_idx: U32Ptr,
    row_offsets: U32Ptr,
    f_fn: F16Ptr,
    f_base: F32Ptr,
    f_scale: F32Ptr,
    f_gamma: F16Ptr,
    router_w: F16Ptr,
    router_bias: F32Ptr,
    w_sg: U8Ptr,
    w_su: U8Ptr,
    w_sd: U8Ptr,
    w_eg: U8Ptr,
    w_eu: U8Ptr,
    w_ed: U8Ptr,
    hidden: Int,
    qkv: Int,
    heads: Int,
    head_dim: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The multi-token layer: the decode kernel's stages in the same order,
    each as its prefill body over `tokens` rows. A barrier separates two
    stages where the later one reads what another core wrote, and two GEMMs
    that may share the prepacked-B scratch."""
    var p = KdaPrefillScratch(
        rows_cap,
        hidden,
        qkv,
        heads,
        head_dim,
        E,
        TOP_K,
        inter,
        moe_dim,
        moe,
        b_scratch_bytes,
    )
    var attn_post = region[Float32](arena, p.attn_post)
    var attn_comb = region[Float32](arena, p.attn_comb)
    var attn_collapsed = region[Float16](arena, p.attn_collapsed)
    var attn_normed = region[Float16](arena, p.attn_normed)
    var q = region[Float16](arena, p.q)
    var k = region[Float16](arena, p.k)
    var v = region[Float16](arena, p.v)
    var f_a = region[Float16](arena, p.f_a)
    var g_a = region[Float16](arena, p.g_a)
    var raw_gate = region[Float16](arena, p.raw_gate)
    var out_gate = region[Float16](arena, p.out_gate)
    var beta = region[Float16](arena, p.beta)
    var conv_out = region[Float32](arena, p.conv_out)
    var core32 = region[Float32](arena, p.core32)
    var core = region[Float16](arena, p.core)
    var attn_out = region[Float16](arena, p.attn_out)
    var mid_streams = region[Float16](arena, p.mid_streams)
    var ffn_post = region[Float32](arena, p.ffn_post)
    var ffn_comb = region[Float32](arena, p.ffn_comb)
    var ffn_collapsed = region[Float16](arena, p.ffn_collapsed)
    var ffn_normed = region[Float16](arena, p.ffn_normed)
    var ffn_out = region[Float16](arena, p.ffn_out)
    var bsc = region[UInt8](arena, p.b_scratch)
    var payload = tokens * hidden * 2

    # Attention site.
    mhc_mapping_body[
        DType.float16,
        DType.float16,
        num_cores,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
    ](
        streams,
        a_fn,
        a_base,
        a_scale,
        attn_post,
        attn_comb,
        attn_collapsed,
        tokens,
        hidden,
    )
    global_barrier[num_cores]()
    rms_norm_stage[num_cores, False, rms_norm_eps](
        attn_collapsed, attn_normed, a_gamma, tokens, hidden
    )
    global_barrier[num_cores]()
    gemm_fp16_stage[num_cores](q, attn_normed, w_q, bsc, tokens, hidden, qkv)
    global_barrier[num_cores]()
    gemm_fp16_stage[num_cores](k, attn_normed, w_k, bsc, tokens, hidden, qkv)
    global_barrier[num_cores]()
    gemm_fp16_stage[num_cores](v, attn_normed, w_v, bsc, tokens, hidden, qkv)
    global_barrier[num_cores]()
    gemm_fp16_stage[num_cores](
        f_a, attn_normed, w_f_a, bsc, tokens, hidden, head_dim
    )
    global_barrier[num_cores]()
    gemm_fp16_stage[num_cores](
        beta, attn_normed, w_b, bsc, tokens, hidden, heads
    )
    global_barrier[num_cores]()
    gemm_fp16_stage[num_cores](
        g_a, attn_normed, w_g_a, bsc, tokens, hidden, head_dim
    )
    global_barrier[num_cores]()
    gemm_fp16_stage[num_cores](raw_gate, f_a, w_f_b, bsc, tokens, head_dim, qkv)
    global_barrier[num_cores]()
    gemm_fp16_stage[num_cores](out_gate, g_a, w_g_b, bsc, tokens, head_dim, qkv)
    global_barrier[num_cores]()
    kda_conv1d_fused_body[num_cores](
        q,
        k,
        v,
        conv_weight,
        conv_pool,
        slot_idx,
        row_offsets,
        conv_out,
        3 * qkv,
        batch,
    )
    global_barrier[num_cores]()
    kda_chunk_body[num_cores, DType.float16](
        conv_out,
        conv_out.unsafe_offset(qkv),
        conv_out.unsafe_offset(2 * qkv),
        raw_gate,
        beta,
        decay_rate,
        dt_bias,
        row_offsets.unsafe_bitcast[Int32](),
        state_pool,
        slot_idx.unsafe_bitcast[Int32](),
        core32,
        heads,
        batch,
        3 * qkv,
    )
    global_barrier[num_cores]()
    kda_gated_norm_body[num_cores](
        core32, out_gate, norm_weight, core, tokens, heads, head_dim, epsilon
    )
    global_barrier[num_cores]()
    gemm_fp16_stage[num_cores](attn_out, core, w_o, bsc, tokens, qkv, hidden)
    prefill_allreduce_phase[num_cores](
        attn_out, payload, n_ranks, data, tcm, signals
    )
    mhc_write_back_body[DType.float16, num_cores](
        streams, attn_out, attn_post, attn_comb, mid_streams, tokens, hidden
    )
    global_barrier[num_cores]()

    # Feed-forward site.
    mhc_mapping_body[
        DType.float16,
        DType.float16,
        num_cores,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
    ](
        mid_streams,
        f_fn,
        f_base,
        f_scale,
        ffn_post,
        ffn_comb,
        ffn_collapsed,
        tokens,
        hidden,
    )
    global_barrier[num_cores]()
    rms_norm_stage[num_cores, False, rms_norm_eps](
        ffn_collapsed, ffn_normed, f_gamma, tokens, hidden
    )
    global_barrier[num_cores]()
    comptime if moe:
        var m = MoePrefillScratch(rows_cap, E, TOP_K, hidden, inter, moe_dim)
        glm53_moe_prefill_body[num_cores, TOP_K, limit, scaling](
            ffn_out,
            region[Float16](arena, p.moe + m.shared),
            region[Float16](arena, p.moe + m.partials),
            region[Float16](arena, p.moe + m.act),
            region[Float32](arena, p.moe + m.scores),
            region[Int32](arena, p.moe + m.router_idx),
            region[Float16](arena, p.moe + m.router_weight),
            region[UInt32](arena, p.moe + m.expert_start),
            region[Int32](arena, p.moe + m.expert_ids),
            region[UInt32](arena, p.moe + m.restore),
            region[UInt32](arena, p.moe + m.counts),
            region[Float16](arena, p.moe + m.expert_in),
            ffn_normed,
            router_w,
            router_bias,
            w_sg,
            w_su,
            w_sd,
            w_eg,
            w_eu,
            w_ed,
            tokens,
            E,
            hidden,
            inter,
            moe_dim,
        )
    else:
        dense_ffn_body[num_cores, limit](
            ffn_out,
            region[Float16](arena, p.moe),
            ffn_normed,
            w_sg,
            w_su,
            w_sd,
            tokens,
            hidden,
            inter,
        )
    prefill_allreduce_phase[num_cores](
        ffn_out, payload, n_ranks, data, tcm, signals
    )
    mhc_write_back_body[DType.float16, num_cores](
        mid_streams, ffn_out, ffn_post, ffn_comb, out_streams, tokens, hidden
    )


comptime _STREAM_WINDOW: Int = 2 if is_aic100() else 4
"""Tiles (64 KiB) of the projections' weights each core's DMA thread keeps in
flight: a full-rate stream slows core 0's small transfers and the cross-core
barrier several times. aic200 has three streaming cores, not fifteen, so the
aggregate stays under aic100's. Untuned on aic200."""

comptime _STREAM_START_CYCLES: Int = 25000 if is_aic100() else 25000
"""When the streams start (PCYCLE ticks), after core 0's mapping has its `fn`
rows. Untuned on aic200."""

comptime _ROUTER_START_CYCLES: Int = 20000 if is_aic100() else 20000
"""How long after the attention all-reduce the workers' DMA threads wait before
they stream the router rows (PCYCLE ticks): core 0's write-back and the
feed-forward mapping's first transfers go first, and the stream is done before
the router phase needs it. Untuned on aic200."""


@always_inline
def _kda_layer_decode[
    num_cores: Int,
    moe: Bool,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_q: F16Ptr,
    w_k: F16Ptr,
    w_v: F16Ptr,
    w_f_a: F16Ptr,
    w_f_b: F16Ptr,
    w_b: F16Ptr,
    w_g_a: F16Ptr,
    w_g_b: F16Ptr,
    w_o: F16Ptr,
    conv_weight: F32Ptr,
    decay_rate: F32Ptr,
    dt_bias: F32Ptr,
    norm_weight: F32Ptr,
    conv_pool: F32Ptr,
    state_pool: F32Ptr,
    slot_idx: U32Ptr,
    f_fn: F16Ptr,
    f_base: F32Ptr,
    f_scale: F32Ptr,
    f_gamma: F16Ptr,
    router_w: F16Ptr,
    router_bias: F32Ptr,
    w_sg: U8Ptr,
    w_su: U8Ptr,
    w_sd: U8Ptr,
    w_eg: U8Ptr,
    w_eu: U8Ptr,
    w_ed: U8Ptr,
    hidden: Int,
    qkv: Int,
    heads: Int,
    head_dim: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    query_scale_bits: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """One layer's decode step for one token; see the module docstring. With
    `moe` false `w_sg`, `w_su` and `w_sd` are the dense MLP's gate, up and
    down grids and the other feed-forward operands are not read."""
    var s = KdaLayerScratch(
        hidden, qkv, heads, head_dim, E, TOP_K, inter, moe_dim, moe
    )
    var attn_post = region[Float32](arena, s.attn_post)
    var attn_comb = region[Float32](arena, s.attn_comb)
    var attn_mix = region[Float32](arena, s.attn_mix)
    var attn_normed = region[Float16](arena, s.attn_normed)
    var q = region[Float16](arena, s.q)
    var k = region[Float16](arena, s.k)
    var v = region[Float16](arena, s.v)
    var f_a = region[Float16](arena, s.f_a)
    var g_a = region[Float16](arena, s.g_a)
    var raw_gate = region[Float16](arena, s.raw_gate)
    var out_gate = region[Float16](arena, s.out_gate)
    var beta = region[Float16](arena, s.beta)
    var core = region[Float16](arena, s.core)
    var attn_out = region[Float16](arena, s.attn_out)
    var mid_streams = region[Float16](arena, s.mid_streams)
    var ffn_post = region[Float32](arena, s.ffn_post)
    var ffn_comb = region[Float32](arena, s.ffn_comb)
    var ffn_mix = region[Float32](arena, s.ffn_mix)
    var ffn_normed = region[Float16](arena, s.ffn_normed)
    var ffn_out = region[Float16](arena, s.ffn_out)
    var payload = hidden * 2
    glm53_stamp_open(arena.unsafe_offset(s.total))
    prefetch_code_first()
    # Core 0 runs the mapping alone. The DMA thread of every other core
    # streams the six projections' weights into VTCM meanwhile, then the
    # `o_proj` rows of the odd cores (they have no KDA core stage to run, so
    # their DMA thread is free through it), and joins the next
    # all-thread barrier when they have landed. The compute threads' barriers
    # up to there are HVX-only.
    var is_dma = Int(npu_thread_idx()) == dma_thread_id()
    # Only HVX threads may join `hvx_global_barrier`. Where the HMX thread is
    # not the DMA thread, it is neither.
    var is_hvx = Int(npu_thread_idx()) < NUM_COMPUTE_THREADS
    # With one head a core pair the even cores run the KDA core stage and the
    # odd ones are free: their DMA thread streams `o_proj` meanwhile.
    var o_resident = heads * 2 == num_cores
    if is_dma:
        # The DMA thread clears the control flags itself: it is the one that
        # waits on `kc_go` early (core 0 has no stream to run first), and the
        # compute thread 0 reaches the launch's first statement much later
        # (the code prefetch above), too late to clear a flag left by the
        # previous launch before it is read.
        layer_flag_clear()
        glm53_resident_stream[num_cores, 6, _STREAM_WINDOW, 0](
            StaticTuple[F16Ptr, 6](w_q, w_k, w_v, w_f_a, w_b, w_g_a),
            StaticTuple[Int, 6](qkv, qkv, qkv, head_dim, heads, head_dim),
            hidden,
            1,
            1,
            num_cores - 1,
            _STREAM_START_CYCLES,
        )
        if o_resident:
            glm53_resident_stream[num_cores, 1, _STREAM_WINDOW, 1](
                StaticTuple[F16Ptr, 1](w_o),
                StaticTuple[Int, 1](hidden),
                qkv,
                1,
                2,
                heads,
                0,
            )

    # Attention site. Its `post` and `comb` are computed beside the
    # all-reduce after the attention, off core 0's path.
    mhc_mapping_decode_body[
        num_cores,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        defer_post_comb=True,
    ](
        streams,
        a_fn,
        a_base,
        a_scale,
        attn_post,
        attn_comb,
        a_gamma,
        attn_normed,
        hidden,
        attn_mix,
        attn_out,
        attn_post,
        attn_comb,
        mid_streams,
    )
    glm53_stamp(ST_MHC_MAP_A)
    if is_hvx:
        hvx_global_barrier[num_cores]()
    glm53_stamp(ST_BAR_MHC_A)
    prefetch_code_rest()
    # The six projections of the normed input in one stream of tiles (the
    # weights are in VTCM as they land), then the two gate projections of
    # theirs.
    glm53_multi_gemv_resident[num_cores, 6, True, 0](
        StaticTuple[F16Ptr, 6](q, k, v, f_a, beta, g_a),
        StaticTuple[F16Ptr, 6](
            attn_normed,
            attn_normed,
            attn_normed,
            attn_normed,
            attn_normed,
            attn_normed,
        ),
        StaticTuple[Int, 6](qkv, qkv, qkv, head_dim, heads, head_dim),
        hidden,
        1,
        1,
        num_cores - 1,
    )
    glm53_stamp(ST_GEMV_PROJ)
    if is_hvx:
        hvx_global_barrier[num_cores]()
    glm53_stamp(ST_BAR_PROJ)
    glm53_multi_gemv[num_cores, 2, False](
        StaticTuple[F16Ptr, 2](raw_gate, out_gate),
        StaticTuple[F16Ptr, 2](f_a, g_a),
        StaticTuple[F16Ptr, 2](w_f_b, w_g_b),
        StaticTuple[Int, 2](qkv, qkv),
        head_dim,
    )
    glm53_stamp(ST_GEMV_GATES)
    if is_hvx:
        hvx_global_barrier[num_cores]()
        if Int(npu_thread_idx()) == 0:
            layer_flag_set(False)
    glm53_stamp(ST_BAR_GATES)
    if is_dma:
        # The core stage's loads read what the projections wrote.
        layer_flag_wait(False)
    kda_decode_core_body[num_cores](
        q,
        k,
        v,
        raw_gate,
        beta,
        out_gate,
        conv_weight,
        decay_rate,
        dt_bias,
        norm_weight,
        conv_pool,
        state_pool,
        slot_idx,
        core,
        heads,
        head_dim,
        1,
        bitcast[DType.float32](UInt32(query_scale_bits)),
        epsilon,
    )
    if is_dma:
        layer_flag_set(True)
        if Int(npu_core_idx()) == 0:
            # Core 0 takes no `o_proj` rows, so its DMA thread is free once
            # the core stage is done: it brings in the feed-forward mapping's
            # `fn` (for the mix to read from VTCM) before the all-reduce.
            glm53_resident_copy(f_fn, MIX_WIDTH * HC_MULT * hidden * 2, 0)
    elif is_hvx:
        # Only a core that ran the stage waits for its DMA thread; the others'
        # are still streaming `o_proj`.
        if Int(npu_thread_idx()) == 0 and (
            not o_resident or Int(npu_core_idx()) % 2 == 0
        ):
            layer_flag_wait(True)
        hvx_global_barrier[num_cores]()
    glm53_stamp(ST_BAR_CORE)
    if o_resident:
        glm53_multi_gemv_resident[num_cores, 1, True, 1](
            StaticTuple[F16Ptr, 1](attn_out),
            StaticTuple[F16Ptr, 1](core),
            StaticTuple[Int, 1](hidden),
            qkv,
            1,
            2,
            heads,
        )
    else:
        glm53_multi_gemv[num_cores, 1, True](
            StaticTuple[F16Ptr, 1](attn_out),
            StaticTuple[F16Ptr, 1](core),
            StaticTuple[F16Ptr, 1](w_o),
            StaticTuple[Int, 1](hidden),
            qkv,
        )
    glm53_stamp(ST_GEMV_O)
    allreduce_begin[num_cores, ST_AR_A](
        attn_out, payload, n_ranks, data, tcm, signals
    )
    mhc_post_comb_decode_body[num_cores, sinkhorn_iters, hc_eps](
        attn_mix, a_base, a_scale, attn_post, attn_comb
    )
    allreduce_end[num_cores, ST_AR_A](n_ranks)
    comptime if moe:
        # The workers' DMA threads bring in their router rows while core 0
        # does the write-back and the feed-forward mapping, and join the
        # barrier after the router phase. Not before: a stream across the
        # collective slows it several times.
        if is_dma and Int(npu_core_idx()) != 0:
            var rr = router_expert_range[True](
                Int(npu_core_idx()),
                E,
                min(num_cores, Int(npu_num_cores())),
            )
            if rr[1] > rr[0]:
                glm53_resident_copy(
                    router_w.unsafe_offset(rr[0] * hidden),
                    (rr[1] - rr[0]) * hidden * 2,
                    _ROUTER_START_CYCLES,
                )

    # Feed-forward site, from the attention site's write-back, which core 0
    # computes into its VTCM (and `mid_streams`) first.
    if Int(npu_core_idx()) == 0 and not is_dma:
        resident_wait_landed()
    mhc_mapping_decode_body[
        num_cores,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        True,
        defer_post_comb=True,
        write_back_first=True,
    ](
        streams,
        resident_router_w(),
        f_base,
        f_scale,
        ffn_post,
        ffn_comb,
        f_gamma,
        ffn_normed,
        hidden,
        ffn_mix,
        attn_out,
        attn_post,
        attn_comb,
        mid_streams,
    )
    glm53_stamp(ST_MHC_MAP_F)
    comptime if moe:
        if is_hvx:
            hvx_global_barrier[num_cores]()
    else:
        global_barrier[num_cores]()
    glm53_stamp(ST_BAR_MHC_F)
    comptime if moe:
        glm53_moe_decode_kernel[num_cores, TOP_K, limit, scaling, True](
            ffn_out,
            region[Float16](arena, s.shared),
            region[Float16](arena, s.partials),
            region[Float32](arena, s.scores),
            region[Int32](arena, s.router_idx),
            region[Float16](arena, s.router_weight),
            region[UInt32](arena, s.expert_start),
            region[Int32](arena, s.expert_ids),
            region[UInt32](arena, s.restore),
            region[UInt32](arena, s.token_order),
            region[Float16](arena, s.expert_in),
            region[Float16](arena, s.gu_shared),
            region[Float16](arena, s.gu_experts),
            ffn_normed,
            router_w,
            router_bias,
            w_sg,
            w_su,
            w_sd,
            w_eg,
            w_eu,
            w_ed,
            1,
            rows_per_pass,
            E,
            hidden,
            inter,
            moe_dim,
        )
    else:
        var gate = region[Float16](arena, s.dense_gate)
        var up = region[Float16](arena, s.dense_up)
        var act = region[Float16](arena, s.dense_act)
        gemv_mxfp8_kernel[num_cores](gate, ffn_normed, w_sg, hidden, inter)
        glm53_stamp(ST_DENSE_GATE)
        core_barrier()
        glm53_stamp(ST_DENSE_BAR_GATE)
        gemv_mxfp8_kernel[num_cores](up, ffn_normed, w_su, hidden, inter)
        glm53_stamp(ST_DENSE_UP)
        global_barrier[num_cores]()
        glm53_stamp(ST_DENSE_BAR_UP)
        swiglu_stage[num_cores, limit](act, gate, up, inter)
        glm53_stamp(ST_DENSE_SWIGLU)
        global_barrier[num_cores]()
        glm53_stamp(ST_DENSE_BAR_SWIGLU)
        gemv_mxfp8_kernel[num_cores](ffn_out, act, w_sd, inter, hidden)
        glm53_stamp(ST_DENSE_DOWN)
    allreduce_begin[num_cores, ST_AR_F](
        ffn_out, payload, n_ranks, data, tcm, signals
    )
    mhc_write_back_prep_body[num_cores, sinkhorn_iters, hc_eps](
        mid_streams, ffn_mix, f_base, f_scale, hidden
    )
    allreduce_end[num_cores, ST_AR_F](n_ranks)
    mhc_write_back_decode_body[num_cores](ffn_out, out_streams, hidden)
    glm53_stamp(ST_WB_F)
    glm53_stamp_close()


# Inlined into its entry, as `_kda_layer_decode` is.
@always_inline
def _kda_layer_decode_rows[
    num_cores: Int,
    moe: Bool,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_q: F16Ptr,
    w_k: F16Ptr,
    w_v: F16Ptr,
    w_f_a: F16Ptr,
    w_f_b: F16Ptr,
    w_b: F16Ptr,
    w_g_a: F16Ptr,
    w_g_b: F16Ptr,
    w_o: F16Ptr,
    conv_weight: F32Ptr,
    decay_rate: F32Ptr,
    dt_bias: F32Ptr,
    norm_weight: F32Ptr,
    conv_pool: F32Ptr,
    state_pool: F32Ptr,
    slot_idx: U32Ptr,
    f_fn: F16Ptr,
    f_base: F32Ptr,
    f_scale: F32Ptr,
    f_gamma: F16Ptr,
    router_w: F16Ptr,
    router_bias: F32Ptr,
    w_sg: U8Ptr,
    w_su: U8Ptr,
    w_sd: U8Ptr,
    w_eg: U8Ptr,
    w_eu: U8Ptr,
    w_ed: U8Ptr,
    hidden: Int,
    qkv: Int,
    heads: Int,
    head_dim: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    query_scale_bits: Int,
    rows: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The decode step of `rows` sequences of one token each, every row
    computed as `_kda_layer_decode` computes it alone: the mHC mapping and
    write-back over the rows (`mhc_mapping_body` and `mhc_write_back_body`,
    whose values the one-row decode bodies reproduce bit for bit), the
    projections through the batched GEMVs (each weight read once per group of
    rows), the KDA core over the rows' own state slots, the MoE one row at a
    time (a row's routed experts meet another row's only by chance, and the
    fold over several rows costs more than a pass per row), and the
    all-reduces over `[rows, hidden]`."""
    var s = KdaRowsScratch(
        rows, hidden, qkv, heads, head_dim, E, TOP_K, inter, moe_dim, moe
    )
    var attn_post = region[Float32](arena, s.attn_post)
    var attn_comb = region[Float32](arena, s.attn_comb)
    var attn_collapsed = region[Float16](arena, s.attn_collapsed)
    var attn_normed = region[Float16](arena, s.attn_normed)
    var q = region[Float16](arena, s.q)
    var k = region[Float16](arena, s.k)
    var v = region[Float16](arena, s.v)
    var f_a = region[Float16](arena, s.f_a)
    var g_a = region[Float16](arena, s.g_a)
    var raw_gate = region[Float16](arena, s.raw_gate)
    var out_gate = region[Float16](arena, s.out_gate)
    var beta = region[Float16](arena, s.beta)
    var core = region[Float16](arena, s.core)
    var attn_out = region[Float16](arena, s.attn_out)
    var mid_streams = region[Float16](arena, s.mid_streams)
    var ffn_post = region[Float32](arena, s.ffn_post)
    var ffn_comb = region[Float32](arena, s.ffn_comb)
    var ffn_collapsed = region[Float16](arena, s.ffn_collapsed)
    var ffn_normed = region[Float16](arena, s.ffn_normed)
    var ffn_out = region[Float16](arena, s.ffn_out)
    var payload = rows * hidden * 2
    prefetch_code_first()

    # Attention site.
    mhc_mapping_body[
        DType.float16,
        DType.float16,
        num_cores,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        decode_rows=True,
    ](
        streams,
        a_fn,
        a_base,
        a_scale,
        attn_post,
        attn_comb,
        attn_collapsed,
        rows,
        hidden,
    )
    global_barrier[num_cores]()
    prefetch_code_rest()
    rms_norm_stage[num_cores, False, rms_norm_eps](
        attn_collapsed, attn_normed, a_gamma, rows, hidden
    )
    global_barrier[num_cores]()
    gemv_rows[num_cores](q, attn_normed, w_q, hidden, qkv, rows)
    core_barrier()
    gemv_rows[num_cores](k, attn_normed, w_k, hidden, qkv, rows)
    core_barrier()
    gemv_rows[num_cores](v, attn_normed, w_v, hidden, qkv, rows)
    core_barrier()
    gemv_rows[num_cores](f_a, attn_normed, w_f_a, hidden, head_dim, rows)
    core_barrier()
    gemv_rows[num_cores](beta, attn_normed, w_b, hidden, heads, rows)
    core_barrier()
    gemv_rows[num_cores](g_a, attn_normed, w_g_a, hidden, head_dim, rows)
    global_barrier[num_cores]()
    gemv_rows[num_cores](raw_gate, f_a, w_f_b, head_dim, qkv, rows)
    core_barrier()
    gemv_rows[num_cores](out_gate, g_a, w_g_b, head_dim, qkv, rows)
    global_barrier[num_cores]()
    kda_decode_core_body[num_cores](
        q,
        k,
        v,
        raw_gate,
        beta,
        out_gate,
        conv_weight,
        decay_rate,
        dt_bias,
        norm_weight,
        conv_pool,
        state_pool,
        slot_idx,
        core,
        heads,
        head_dim,
        rows,
        bitcast[DType.float32](UInt32(query_scale_bits)),
        epsilon,
    )
    global_barrier[num_cores]()
    gemv_rows[num_cores](attn_out, core, w_o, qkv, hidden, rows)
    allreduce_phase[num_cores](attn_out, payload, n_ranks, data, tcm, signals)
    if n_ranks == 1:
        global_barrier[num_cores]()
    mhc_write_back_body[DType.float16, num_cores](
        streams, attn_out, attn_post, attn_comb, mid_streams, rows, hidden
    )
    global_barrier[num_cores]()

    # Feed-forward site.
    mhc_mapping_body[
        DType.float16,
        DType.float16,
        num_cores,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        decode_rows=True,
    ](
        mid_streams,
        f_fn,
        f_base,
        f_scale,
        ffn_post,
        ffn_comb,
        ffn_collapsed,
        rows,
        hidden,
    )
    global_barrier[num_cores]()
    rms_norm_stage[num_cores, False, rms_norm_eps](
        ffn_collapsed, ffn_normed, f_gamma, rows, hidden
    )
    global_barrier[num_cores]()
    comptime if moe:
        var one = KdaLayerScratch(
            hidden, qkv, heads, head_dim, E, TOP_K, inter, moe_dim, moe
        )
        var m = arena.unsafe_offset(s.one_row)
        for r in range(rows):
            if r > 0:
                # The previous row's combine still reads the routing tables.
                global_barrier[num_cores]()
            glm53_moe_decode_kernel[num_cores, TOP_K, limit, scaling](
                ffn_out.unsafe_offset(r * hidden),
                region[Float16](m, one.shared),
                region[Float16](m, one.partials),
                region[Float32](m, one.scores),
                region[Int32](m, one.router_idx),
                region[Float16](m, one.router_weight),
                region[UInt32](m, one.expert_start),
                region[Int32](m, one.expert_ids),
                region[UInt32](m, one.restore),
                region[UInt32](m, one.token_order),
                region[Float16](m, one.expert_in),
                region[Float16](m, one.gu_shared),
                region[Float16](m, one.gu_experts),
                ffn_normed.unsafe_offset(r * hidden),
                router_w,
                router_bias,
                w_sg,
                w_su,
                w_sd,
                w_eg,
                w_eu,
                w_ed,
                1,
                rows_per_pass,
                E,
                hidden,
                inter,
                moe_dim,
            )
    else:
        var gate = region[Float16](arena, s.dense_gate)
        var up = region[Float16](arena, s.dense_up)
        var act = region[Float16](arena, s.dense_act)
        gemv_mxfp8_rows[num_cores](gate, ffn_normed, w_sg, hidden, inter, rows)
        core_barrier()
        gemv_mxfp8_rows[num_cores](up, ffn_normed, w_su, hidden, inter, rows)
        global_barrier[num_cores]()
        swiglu_stage[num_cores, limit](act, gate, up, rows * inter)
        global_barrier[num_cores]()
        gemv_mxfp8_rows[num_cores](ffn_out, act, w_sd, inter, hidden, rows)
    allreduce_phase[num_cores](ffn_out, payload, n_ranks, data, tcm, signals)
    if n_ranks == 1:
        global_barrier[num_cores]()
    mhc_write_back_body[DType.float16, num_cores](
        mid_streams, ffn_out, ffn_post, ffn_comb, out_streams, rows, hidden
    )


@inline(.never)
def glm53_kda_layer_kernel[
    num_cores: Int,
    moe: Bool,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_q: F16Ptr,
    w_k: F16Ptr,
    w_v: F16Ptr,
    w_f_a: F16Ptr,
    w_f_b: F16Ptr,
    w_b: F16Ptr,
    w_g_a: F16Ptr,
    w_g_b: F16Ptr,
    w_o: F16Ptr,
    conv_weight: F32Ptr,
    decay_rate: F32Ptr,
    dt_bias: F32Ptr,
    norm_weight: F32Ptr,
    conv_pool: F32Ptr,
    state_pool: F32Ptr,
    slot_idx: U32Ptr,
    f_fn: F16Ptr,
    f_base: F32Ptr,
    f_scale: F32Ptr,
    f_gamma: F16Ptr,
    router_w: F16Ptr,
    router_bias: F32Ptr,
    w_sg: U8Ptr,
    w_su: U8Ptr,
    w_sd: U8Ptr,
    w_eg: U8Ptr,
    w_eu: U8Ptr,
    w_ed: U8Ptr,
    hidden: Int,
    qkv: Int,
    heads: Int,
    head_dim: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    query_scale_bits: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The decode launch's entry: one token, see `_kda_layer_decode`. It is separate from
    `glm53_kda_layer_prefill_kernel` so a decode launch loads none of the prefill
    code: the device's per-launch preparation grows with the loaded image."""
    # `fix` rebases pointers a packed launch maps by a shared descriptor.
    var raw = StaticTuple[Int, 35](
        Int(streams),
        Int(out_streams),
        Int(arena),
        Int(a_fn),
        Int(a_base),
        Int(a_scale),
        Int(a_gamma),
        Int(w_q),
        Int(w_k),
        Int(w_v),
        Int(w_f_a),
        Int(w_f_b),
        Int(w_b),
        Int(w_g_a),
        Int(w_g_b),
        Int(w_o),
        Int(conv_weight),
        Int(decay_rate),
        Int(dt_bias),
        Int(norm_weight),
        Int(conv_pool),
        Int(state_pool),
        Int(slot_idx),
        Int(f_fn),
        Int(f_base),
        Int(f_scale),
        Int(f_gamma),
        Int(router_w),
        Int(router_bias),
        Int(w_sg),
        Int(w_su),
        Int(w_sd),
        Int(w_eg),
        Int(w_eu),
        Int(w_ed),
    )
    _kda_layer_decode[
        num_cores,
        moe,
        TOP_K,
        limit,
        scaling,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        epsilon,
    ](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Float16](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[Float32](raw, fix, 4),
        layer_ptr[Float32](raw, fix, 5),
        layer_ptr[Float16](raw, fix, 6),
        layer_ptr[Float16](raw, fix, 7),
        layer_ptr[Float16](raw, fix, 8),
        layer_ptr[Float16](raw, fix, 9),
        layer_ptr[Float16](raw, fix, 10),
        layer_ptr[Float16](raw, fix, 11),
        layer_ptr[Float16](raw, fix, 12),
        layer_ptr[Float16](raw, fix, 13),
        layer_ptr[Float16](raw, fix, 14),
        layer_ptr[Float16](raw, fix, 15),
        layer_ptr[Float32](raw, fix, 16),
        layer_ptr[Float32](raw, fix, 17),
        layer_ptr[Float32](raw, fix, 18),
        layer_ptr[Float32](raw, fix, 19),
        layer_ptr[Float32](raw, fix, 20),
        layer_ptr[Float32](raw, fix, 21),
        layer_ptr[UInt32](raw, fix, 22),
        layer_ptr[Float16](raw, fix, 23),
        layer_ptr[Float32](raw, fix, 24),
        layer_ptr[Float32](raw, fix, 25),
        layer_ptr[Float16](raw, fix, 26),
        layer_ptr[Float16](raw, fix, 27),
        layer_ptr[Float32](raw, fix, 28),
        layer_ptr[UInt8](raw, fix, 29),
        layer_ptr[UInt8](raw, fix, 30),
        layer_ptr[UInt8](raw, fix, 31),
        layer_ptr[UInt8](raw, fix, 32),
        layer_ptr[UInt8](raw, fix, 33),
        layer_ptr[UInt8](raw, fix, 34),
        hidden,
        qkv,
        heads,
        head_dim,
        E,
        inter,
        moe_dim,
        rows_per_pass,
        n_ranks,
        query_scale_bits,
        data,
        tcm,
        signals,
    )


@inline(.never)
def glm53_kda_layer_rows_kernel[
    num_cores: Int,
    moe: Bool,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_q: F16Ptr,
    w_k: F16Ptr,
    w_v: F16Ptr,
    w_f_a: F16Ptr,
    w_f_b: F16Ptr,
    w_b: F16Ptr,
    w_g_a: F16Ptr,
    w_g_b: F16Ptr,
    w_o: F16Ptr,
    conv_weight: F32Ptr,
    decay_rate: F32Ptr,
    dt_bias: F32Ptr,
    norm_weight: F32Ptr,
    conv_pool: F32Ptr,
    state_pool: F32Ptr,
    slot_idx: U32Ptr,
    f_fn: F16Ptr,
    f_base: F32Ptr,
    f_scale: F32Ptr,
    f_gamma: F16Ptr,
    router_w: F16Ptr,
    router_bias: F32Ptr,
    w_sg: U8Ptr,
    w_su: U8Ptr,
    w_sd: U8Ptr,
    w_eg: U8Ptr,
    w_eu: U8Ptr,
    w_ed: U8Ptr,
    hidden: Int,
    qkv: Int,
    heads: Int,
    head_dim: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    query_scale_bits: Int,
    rows: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The decode launch's entry for `rows` sequences of one token each, see
    `_kda_layer_decode_rows`. It is separate from `glm53_kda_layer_kernel` so
    a one-row launch's image stays as it is."""
    # `fix` rebases pointers a packed launch maps by a shared descriptor.
    var raw = StaticTuple[Int, 35](
        Int(streams),
        Int(out_streams),
        Int(arena),
        Int(a_fn),
        Int(a_base),
        Int(a_scale),
        Int(a_gamma),
        Int(w_q),
        Int(w_k),
        Int(w_v),
        Int(w_f_a),
        Int(w_f_b),
        Int(w_b),
        Int(w_g_a),
        Int(w_g_b),
        Int(w_o),
        Int(conv_weight),
        Int(decay_rate),
        Int(dt_bias),
        Int(norm_weight),
        Int(conv_pool),
        Int(state_pool),
        Int(slot_idx),
        Int(f_fn),
        Int(f_base),
        Int(f_scale),
        Int(f_gamma),
        Int(router_w),
        Int(router_bias),
        Int(w_sg),
        Int(w_su),
        Int(w_sd),
        Int(w_eg),
        Int(w_eu),
        Int(w_ed),
    )
    _kda_layer_decode_rows[
        num_cores,
        moe,
        TOP_K,
        limit,
        scaling,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        epsilon,
    ](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Float16](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[Float32](raw, fix, 4),
        layer_ptr[Float32](raw, fix, 5),
        layer_ptr[Float16](raw, fix, 6),
        layer_ptr[Float16](raw, fix, 7),
        layer_ptr[Float16](raw, fix, 8),
        layer_ptr[Float16](raw, fix, 9),
        layer_ptr[Float16](raw, fix, 10),
        layer_ptr[Float16](raw, fix, 11),
        layer_ptr[Float16](raw, fix, 12),
        layer_ptr[Float16](raw, fix, 13),
        layer_ptr[Float16](raw, fix, 14),
        layer_ptr[Float16](raw, fix, 15),
        layer_ptr[Float32](raw, fix, 16),
        layer_ptr[Float32](raw, fix, 17),
        layer_ptr[Float32](raw, fix, 18),
        layer_ptr[Float32](raw, fix, 19),
        layer_ptr[Float32](raw, fix, 20),
        layer_ptr[Float32](raw, fix, 21),
        layer_ptr[UInt32](raw, fix, 22),
        layer_ptr[Float16](raw, fix, 23),
        layer_ptr[Float32](raw, fix, 24),
        layer_ptr[Float32](raw, fix, 25),
        layer_ptr[Float16](raw, fix, 26),
        layer_ptr[Float16](raw, fix, 27),
        layer_ptr[Float32](raw, fix, 28),
        layer_ptr[UInt8](raw, fix, 29),
        layer_ptr[UInt8](raw, fix, 30),
        layer_ptr[UInt8](raw, fix, 31),
        layer_ptr[UInt8](raw, fix, 32),
        layer_ptr[UInt8](raw, fix, 33),
        layer_ptr[UInt8](raw, fix, 34),
        hidden,
        qkv,
        heads,
        head_dim,
        E,
        inter,
        moe_dim,
        rows_per_pass,
        n_ranks,
        query_scale_bits,
        rows,
        data,
        tcm,
        signals,
    )


@inline(.never)
def glm53_kda_layer_prefill_kernel[
    num_cores: Int,
    moe: Bool,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_q: F16Ptr,
    w_k: F16Ptr,
    w_v: F16Ptr,
    w_f_a: F16Ptr,
    w_f_b: F16Ptr,
    w_b: F16Ptr,
    w_g_a: F16Ptr,
    w_g_b: F16Ptr,
    w_o: F16Ptr,
    conv_weight: F32Ptr,
    decay_rate: F32Ptr,
    dt_bias: F32Ptr,
    norm_weight: F32Ptr,
    conv_pool: F32Ptr,
    state_pool: F32Ptr,
    slot_idx: U32Ptr,
    row_offsets: U32Ptr,
    f_fn: F16Ptr,
    f_base: F32Ptr,
    f_scale: F32Ptr,
    f_gamma: F16Ptr,
    router_w: F16Ptr,
    router_bias: F32Ptr,
    w_sg: U8Ptr,
    w_su: U8Ptr,
    w_sd: U8Ptr,
    w_eg: U8Ptr,
    w_eu: U8Ptr,
    w_ed: U8Ptr,
    hidden: Int,
    qkv: Int,
    heads: Int,
    head_dim: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    query_scale_bits: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The launch entry for more than one token: the prefill bodies (the host
    launches `glm53_kda_layer_kernel` itself for one token, so a decode launch
    loads none of the prefill code and its per-launch preparation on the
    device stays that of the decode image)."""
    # `fix` rebases pointers a packed launch maps by a shared descriptor.
    var raw = StaticTuple[Int, 36](
        Int(streams),
        Int(out_streams),
        Int(arena),
        Int(a_fn),
        Int(a_base),
        Int(a_scale),
        Int(a_gamma),
        Int(w_q),
        Int(w_k),
        Int(w_v),
        Int(w_f_a),
        Int(w_f_b),
        Int(w_b),
        Int(w_g_a),
        Int(w_g_b),
        Int(w_o),
        Int(conv_weight),
        Int(decay_rate),
        Int(dt_bias),
        Int(norm_weight),
        Int(conv_pool),
        Int(state_pool),
        Int(slot_idx),
        Int(row_offsets),
        Int(f_fn),
        Int(f_base),
        Int(f_scale),
        Int(f_gamma),
        Int(router_w),
        Int(router_bias),
        Int(w_sg),
        Int(w_su),
        Int(w_sd),
        Int(w_eg),
        Int(w_eu),
        Int(w_ed),
    )
    _kda_layer_prefill[
        num_cores,
        moe,
        TOP_K,
        limit,
        scaling,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        epsilon,
    ](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Float16](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[Float32](raw, fix, 4),
        layer_ptr[Float32](raw, fix, 5),
        layer_ptr[Float16](raw, fix, 6),
        layer_ptr[Float16](raw, fix, 7),
        layer_ptr[Float16](raw, fix, 8),
        layer_ptr[Float16](raw, fix, 9),
        layer_ptr[Float16](raw, fix, 10),
        layer_ptr[Float16](raw, fix, 11),
        layer_ptr[Float16](raw, fix, 12),
        layer_ptr[Float16](raw, fix, 13),
        layer_ptr[Float16](raw, fix, 14),
        layer_ptr[Float16](raw, fix, 15),
        layer_ptr[Float32](raw, fix, 16),
        layer_ptr[Float32](raw, fix, 17),
        layer_ptr[Float32](raw, fix, 18),
        layer_ptr[Float32](raw, fix, 19),
        layer_ptr[Float32](raw, fix, 20),
        layer_ptr[Float32](raw, fix, 21),
        layer_ptr[UInt32](raw, fix, 22),
        layer_ptr[UInt32](raw, fix, 23),
        layer_ptr[Float16](raw, fix, 24),
        layer_ptr[Float32](raw, fix, 25),
        layer_ptr[Float32](raw, fix, 26),
        layer_ptr[Float16](raw, fix, 27),
        layer_ptr[Float16](raw, fix, 28),
        layer_ptr[Float32](raw, fix, 29),
        layer_ptr[UInt8](raw, fix, 30),
        layer_ptr[UInt8](raw, fix, 31),
        layer_ptr[UInt8](raw, fix, 32),
        layer_ptr[UInt8](raw, fix, 33),
        layer_ptr[UInt8](raw, fix, 34),
        layer_ptr[UInt8](raw, fix, 35),
        hidden,
        qkv,
        heads,
        head_dim,
        E,
        inter,
        moe_dim,
        n_ranks,
        tokens,
        batch,
        rows_cap,
        b_scratch_bytes,
        data,
        tcm,
        signals,
    )


def _check_kda_layer[
    name: StaticString
](
    rows: Int,
    streams_dim: Int,
    hidden: Int,
    qkv: Int,
    heads: Int,
    head_dim: Int,
    q_rows: Int,
    o_rows: Int,
    b_rows: Int,
    batch: Int,
    num_ranks: Int,
) raises:
    if rows < 1 or batch < 1 or rows > glm53_moe_prefill_max_rows(1):
        raise Error(name, ": ", rows, " rows over ", batch, " sequences")
    if streams_dim != HC_MULT:
        raise Error(name, ": streams must be [1, ", HC_MULT, ", hidden]")
    if q_rows != qkv or o_rows != hidden or b_rows != heads:
        raise Error(name, ": a projection's rows are off")
    if hidden % 64 != 0 or head_dim % 64 != 0:
        raise Error(name, ": hidden and head_dim must be multiples of 64")
    if num_ranks > 1:
        _ar_require_pow2[name](num_ranks)
    if hidden > QSHMEM_ALLREDUCE_MAX_ELEMS:
        raise Error(name, ": the collective payload exceeds one slot")


def _kda_layer_launch[
    moe: Bool,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR],
    hidden: Int,
    qkv: Int,
    heads: Int,
    head_dim: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rank: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
) raises:
    """Allocates the arena, fills the arena slot of `ptrs` and launches. The
    arena is the decode layout for one token, else the prefill layout for
    `align_up(tokens, PREFILL_ROWS)` rows."""
    var rows_per_pass = 1
    if moe:
        rows_per_pass = glm53_moe_rows_per_pass(
            _LAYER_CORES, E, TOP_K, hidden, inter, moe_dim
        )
        if rows_per_pass < 1:
            raise Error("glm53_kda_layer: one row does not fit a MoE pass")
    # The scale is rounded once from float64 here: the NSP faults on runtime
    # float64 arithmetic.
    var query_scale_bits = Int(
        bitcast[DType.uint32](Float32(1.0 / sqrt(Float64(head_dim))))
    )
    var rows_cap = align_up(tokens, PREFILL_ROWS)
    var b_scratch_bytes = max(
        max_b_scratch_bytes(rows_cap, hidden, qkv),
        max_b_scratch_bytes(rows_cap, hidden, head_dim),
        max_b_scratch_bytes(rows_cap, hidden, heads),
        max_b_scratch_bytes(rows_cap, head_dim, qkv),
        max_b_scratch_bytes(rows_cap, qkv, hidden),
    )
    var prefill_bytes = KdaPrefillScratch(
        rows_cap,
        hidden,
        qkv,
        heads,
        head_dim,
        E,
        TOP_K,
        inter,
        moe_dim,
        moe,
        b_scratch_bytes,
    ).total
    # A step of sequences of one token each decodes them as rows.
    var multi_row = (
        tokens > 1 and tokens == batch and tokens <= KDA_DECODE_MAX_ROWS
    )
    if tokens > 1 and not multi_row:
        if moe:
            glm53_moe_prefill_check(tokens, E, TOP_K, hidden, inter, moe_dim)
        var arena = ctx.enqueue_create_buffer[DType.uint8](prefill_bytes)
        var all_ptrs = ptrs
        all_ptrs[2] = (
            arena.unsafe_ptr().as_unsafe_any_origin().unsafe_bitcast[NoneType]()
        )
        comptime prefill_kernel = glm53_kda_layer_prefill_kernel[
            _LAYER_CORES,
            moe,
            TOP_K,
            limit,
            scaling,
            sinkhorn_iters,
            hc_eps,
            rms_norm_eps,
            epsilon,
        ]
        var ints = StaticTuple[Int, _NINT](
            hidden,
            qkv,
            heads,
            head_dim,
            E,
            inter,
            moe_dim,
            rows_per_pass,
            n_ranks,
            query_scale_bits,
            tokens,
            batch,
            rows_cap,
            b_scratch_bytes,
        )
        enqueue_layer[prefill_kernel, packed=True](
            ctx,
            all_ptrs,
            ints,
            UInt32(rank),
            UInt32(n_ranks),
            two_stage_data=True,
        )
        _ = arena^
        return
    # The decode launch streams weights into a fixed VTCM arena. Without
    # resident `o_proj` rows (group 1), the projections may take all of it.
    var o_resident = heads * 2 == _LAYER_CORES
    if (
        not glm53_resident_fits[6, 0](
            StaticTuple[Int, 6](qkv, qkv, qkv, head_dim, heads, head_dim),
            _LAYER_CORES - 1,
            hidden,
            alone=not o_resident,
        )
        or (
            o_resident
            and not glm53_resident_fits[1, 1](
                StaticTuple[Int, 1](hidden), heads, qkv
            )
        )
        or not glm53_resident_copy_fits(MIX_WIDTH * HC_MULT * hidden * 2)
        or (
            moe
            and not glm53_resident_copy_fits(
                ceildiv(E, _LAYER_CORES - 1) * hidden * 2
            )
        )
    ):
        raise Error("glm53_kda_layer: the resident weights do not fit VTCM")
    # A step of rows takes the arena a prefill of as many tokens takes, with
    # the rows' layout inside it: the runtime replays a recorded launch only
    # when its buffers come back from the pool alike, so a decode step of
    # rows keeps the prefill steps' allocation pattern.
    var arena = ctx.enqueue_create_buffer[DType.uint8](
        max(
            prefill_bytes,
            KdaRowsScratch(
                tokens,
                hidden,
                qkv,
                heads,
                head_dim,
                E,
                TOP_K,
                inter,
                moe_dim,
                moe,
            ).total,
        ) if multi_row else KdaLayerScratch(
            hidden, qkv, heads, head_dim, E, TOP_K, inter, moe_dim, moe
        ).total
    )
    # The decode kernel takes the operands it always has: the prefill-only
    # `input_row_offsets` is left out.
    var decode_ptrs = StaticTuple[
        Pointer[NoneType, MutUnsafeAnyOrigin], _DECODE_NPTR
    ]()
    for i in range(_NPTR):
        if i < _ROW_OFFSETS_PTR:
            decode_ptrs[i] = ptrs[i]
        elif i > _ROW_OFFSETS_PTR:
            decode_ptrs[i - 1] = ptrs[i]
    decode_ptrs[2] = (
        arena.unsafe_ptr().as_unsafe_any_origin().unsafe_bitcast[NoneType]()
    )
    if multi_row:
        comptime rows_kernel = glm53_kda_layer_rows_kernel[
            _LAYER_CORES,
            moe,
            TOP_K,
            limit,
            scaling,
            sinkhorn_iters,
            hc_eps,
            rms_norm_eps,
            epsilon,
        ]
        var rows_ints = StaticTuple[Int, _ROWS_NINT](
            hidden,
            qkv,
            heads,
            head_dim,
            E,
            inter,
            moe_dim,
            rows_per_pass,
            n_ranks,
            query_scale_bits,
            tokens,
        )
        enqueue_layer[rows_kernel, packed=True](
            ctx, decode_ptrs, rows_ints, UInt32(rank), UInt32(n_ranks)
        )
        _ = arena^
        return
    comptime kernel = glm53_kda_layer_kernel[
        _LAYER_CORES,
        moe,
        TOP_K,
        limit,
        scaling,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        epsilon,
    ]
    var ints = StaticTuple[Int, _DECODE_NINT](
        hidden,
        qkv,
        heads,
        head_dim,
        E,
        inter,
        moe_dim,
        rows_per_pass,
        n_ranks,
        query_scale_bits,
    )
    enqueue_layer[kernel, packed=True](
        ctx, decode_ptrs, ints, UInt32(rank), UInt32(n_ranks)
    )
    _ = arena^


@always_inline
def _p[
    dtype: DType, rank: Int
](t: Some[Tensor]) -> Pointer[NoneType, MutUnsafeAnyOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    comptime assert type_of(t).rank == rank
    return (
        t.to_tile_tensor[dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType]()
    )


@extensibility.register("attention.glm53_kda_layer", DRAGONFLY)
struct Glm53KdaLayer:
    """A KDA layer with an MoE feed-forward as one launch; see the module
    docstring.

    Output `out_streams [1, 4, hidden]` fp16. Values, in kernel order:
    `streams`; the attention site's `fn`, `base`, `scale`, `gamma` (the input
    norm); the eight projections `q`, `k`, `v`, `f_a`, `f_b`, `b`, `g_a`,
    `g_b` and `o_proj` (fp16 `[N, K]`); `conv_weight`, `decay_rate`,
    `dt_bias`, `norm_weight` (fp32), `conv_pool`, `state_pool` (mutated) and
    `slot_idx` as `attention.glm53.kda.decode_core` takes them; the feed-forward
    site's `fn`, `base`, `scale`, `gamma`; then `moe.glm53.decode`'s
    `gate_weight`, `bias` and six grids. Parameters: `moe.glm53.decode`'s,
    the mHC site's (`sinkhorn_iters`, `hc_eps`, `rms_norm_eps`, also the two
    input norms'), `epsilon` (the KDA output norm's) and `rank_id`,
    `num_ranks` of the collectives."""

    @staticmethod
    def execute[
        top_k: Int,
        shared_dim: Int,
        moe_dim: Int,
        swiglu_limit: Float32,
        routed_scaling_factor: Float32,
        sinkhorn_iters: Int = 20,
        hc_eps: Float32 = 1e-6,
        rms_norm_eps: Float32 = 1e-5,
        epsilon: Float32 = 1e-5,
        rank_id: Int = 0,
        num_ranks: Int = 1,
    ](
        out_streams: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        attn_fn: Some[Input & Tensor],
        attn_base: Some[Input & Tensor],
        attn_scale: Some[Input & Tensor],
        attn_gamma: Some[Input & Tensor],
        q_proj: Some[Input & Tensor],
        k_proj: Some[Input & Tensor],
        v_proj: Some[Input & Tensor],
        f_a_proj: Some[Input & Tensor],
        f_b_proj: Some[Input & Tensor],
        b_proj: Some[Input & Tensor],
        g_a_proj: Some[Input & Tensor],
        g_b_proj: Some[Input & Tensor],
        o_proj: Some[Input & Tensor],
        conv_weight: Some[Input & Tensor],
        decay_rate: Some[Input & Tensor],
        dt_bias: Some[Input & Tensor],
        norm_weight: Some[Input & Tensor],
        conv_pool: Some[MutableInput & Tensor],
        state_pool: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        ffn_fn: Some[Input & Tensor],
        ffn_base: Some[Input & Tensor],
        ffn_scale: Some[Input & Tensor],
        ffn_gamma: Some[Input & Tensor],
        gate_weight: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        shared_gate: Some[Input & Tensor],
        shared_up: Some[Input & Tensor],
        shared_down: Some[Input & Tensor],
        experts_gate: Some[Input & Tensor],
        experts_up: Some[Input & Tensor],
        experts_down: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "attention.glm53_kda_layer"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert (
            top_k > 0 and shared_dim > 0 and moe_dim > 0
        ), "glm53_kda_layer: top_k, shared_dim and moe_dim must be positive"
        var hidden = Int(streams.shape()[2].value())
        var heads = Int(decay_rate.shape()[0].value())
        var head_dim = Int(norm_weight.shape()[0].value())
        var qkv = heads * head_dim
        var E = Int(gate_weight.shape()[0].value())
        _check_kda_layer[name](
            Int(streams.shape()[0].value()),
            Int(streams.shape()[1].value()),
            hidden,
            qkv,
            heads,
            head_dim,
            Int(q_proj.shape()[0].value()),
            Int(o_proj.shape()[0].value()),
            Int(b_proj.shape()[0].value()),
            Int(slot_idx.shape()[0].value()),
            num_ranks,
        )
        if (
            Int(gate_weight.shape()[1].value()) != hidden
            or Int(bias.shape()[0].value()) != E
        ):
            raise Error(name, ": the router must be [E, hidden] and [E]")
        _kda_layer_launch[
            True,
            top_k,
            swiglu_limit,
            routed_scaling_factor,
            sinkhorn_iters,
            hc_eps,
            rms_norm_eps,
            epsilon,
        ](
            ctx,
            StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR](
                _p[.float16, 3](streams),
                _p[.float16, 3](out_streams),
                _p[.float16, 3](streams),
                _p[.float16, 2](attn_fn),
                _p[.float32, 1](attn_base),
                _p[.float32, 1](attn_scale),
                _p[.float16, 1](attn_gamma),
                _p[.float16, 2](q_proj),
                _p[.float16, 2](k_proj),
                _p[.float16, 2](v_proj),
                _p[.float16, 2](f_a_proj),
                _p[.float16, 2](f_b_proj),
                _p[.float16, 2](b_proj),
                _p[.float16, 2](g_a_proj),
                _p[.float16, 2](g_b_proj),
                _p[.float16, 2](o_proj),
                _p[.float32, 2](conv_weight),
                _p[.float32, 1](decay_rate),
                _p[.float32, 2](dt_bias),
                _p[.float32, 1](norm_weight),
                _p[.float32, 3](conv_pool),
                _p[.float32, 4](state_pool),
                _p[.uint32, 1](slot_idx),
                _p[.uint32, 1](input_row_offsets),
                _p[.float16, 2](ffn_fn),
                _p[.float32, 1](ffn_base),
                _p[.float32, 1](ffn_scale),
                _p[.float16, 1](ffn_gamma),
                _p[.float16, 2](gate_weight),
                _p[.float32, 1](bias),
                _p[.uint8, 2](shared_gate),
                _p[.uint8, 2](shared_up),
                _p[.uint8, 2](shared_down),
                _p[.uint8, 3](experts_gate),
                _p[.uint8, 3](experts_up),
                _p[.uint8, 3](experts_down),
            ),
            hidden,
            qkv,
            heads,
            head_dim,
            E,
            shared_dim,
            moe_dim,
            rank_id,
            num_ranks,
            Int(streams.shape()[0].value()),
            Int(slot_idx.shape()[0].value()),
        )


@extensibility.register("attention.glm53_kda_layer.dense", DRAGONFLY)
struct Glm53KdaLayerDense:
    """`attention.glm53_kda_layer` with the dense MLP in place of the MoE:
    the last operands are the MLP's MXFP8 `gate`, `up` and `down` grids
    (`matmul.mxfp8`'s operands, `[intermediate, hidden]` rows) and the
    parameter `intermediate` the local intermediate width. Parameter
    `swiglu_limit` clamps the activation."""

    @staticmethod
    def execute[
        intermediate: Int,
        swiglu_limit: Float32,
        sinkhorn_iters: Int = 20,
        hc_eps: Float32 = 1e-6,
        rms_norm_eps: Float32 = 1e-5,
        epsilon: Float32 = 1e-5,
        rank_id: Int = 0,
        num_ranks: Int = 1,
    ](
        out_streams: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        attn_fn: Some[Input & Tensor],
        attn_base: Some[Input & Tensor],
        attn_scale: Some[Input & Tensor],
        attn_gamma: Some[Input & Tensor],
        q_proj: Some[Input & Tensor],
        k_proj: Some[Input & Tensor],
        v_proj: Some[Input & Tensor],
        f_a_proj: Some[Input & Tensor],
        f_b_proj: Some[Input & Tensor],
        b_proj: Some[Input & Tensor],
        g_a_proj: Some[Input & Tensor],
        g_b_proj: Some[Input & Tensor],
        o_proj: Some[Input & Tensor],
        conv_weight: Some[Input & Tensor],
        decay_rate: Some[Input & Tensor],
        dt_bias: Some[Input & Tensor],
        norm_weight: Some[Input & Tensor],
        conv_pool: Some[MutableInput & Tensor],
        state_pool: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        ffn_fn: Some[Input & Tensor],
        ffn_base: Some[Input & Tensor],
        ffn_scale: Some[Input & Tensor],
        ffn_gamma: Some[Input & Tensor],
        gate_grid: Some[Input & Tensor],
        up_grid: Some[Input & Tensor],
        down_grid: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "attention.glm53_kda_layer.dense"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert (
            intermediate > 0 and swiglu_limit > 0
        ), "glm53_kda_layer.dense: intermediate and swiglu_limit must be > 0"
        var hidden = Int(streams.shape()[2].value())
        var heads = Int(decay_rate.shape()[0].value())
        var head_dim = Int(norm_weight.shape()[0].value())
        var qkv = heads * head_dim
        _check_kda_layer[name](
            Int(streams.shape()[0].value()),
            Int(streams.shape()[1].value()),
            hidden,
            qkv,
            heads,
            head_dim,
            Int(q_proj.shape()[0].value()),
            Int(o_proj.shape()[0].value()),
            Int(b_proj.shape()[0].value()),
            Int(slot_idx.shape()[0].value()),
            num_ranks,
        )
        _kda_layer_launch[
            False,
            1,
            swiglu_limit,
            Float32(1.0),
            sinkhorn_iters,
            hc_eps,
            rms_norm_eps,
            epsilon,
        ](
            ctx,
            StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR](
                _p[.float16, 3](streams),
                _p[.float16, 3](out_streams),
                _p[.float16, 3](streams),
                _p[.float16, 2](attn_fn),
                _p[.float32, 1](attn_base),
                _p[.float32, 1](attn_scale),
                _p[.float16, 1](attn_gamma),
                _p[.float16, 2](q_proj),
                _p[.float16, 2](k_proj),
                _p[.float16, 2](v_proj),
                _p[.float16, 2](f_a_proj),
                _p[.float16, 2](f_b_proj),
                _p[.float16, 2](b_proj),
                _p[.float16, 2](g_a_proj),
                _p[.float16, 2](g_b_proj),
                _p[.float16, 2](o_proj),
                _p[.float32, 2](conv_weight),
                _p[.float32, 1](decay_rate),
                _p[.float32, 2](dt_bias),
                _p[.float32, 1](norm_weight),
                _p[.float32, 3](conv_pool),
                _p[.float32, 4](state_pool),
                _p[.uint32, 1](slot_idx),
                _p[.uint32, 1](input_row_offsets),
                _p[.float16, 2](ffn_fn),
                _p[.float32, 1](ffn_base),
                _p[.float32, 1](ffn_scale),
                _p[.float16, 1](ffn_gamma),
                _p[.float16, 3](streams),
                _p[.float32, 1](ffn_base),
                _p[.uint8, 2](gate_grid),
                _p[.uint8, 2](up_grid),
                _p[.uint8, 2](down_grid),
                _p[.uint8, 2](down_grid),
                _p[.uint8, 2](down_grid),
                _p[.uint8, 2](down_grid),
            ),
            hidden,
            qkv,
            heads,
            head_dim,
            0,
            intermediate,
            0,
            rank_id,
            num_ranks,
            Int(streams.shape()[0].value()),
            Int(slot_idx.shape()[0].value()),
        )
