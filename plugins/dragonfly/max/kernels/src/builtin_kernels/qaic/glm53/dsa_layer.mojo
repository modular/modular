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
"""`attention.glm53_dsa_layer`: a GLM-5.3-Flash DSA decoder layer as one
launch, for decode and prefill.

Target: AI100 (aic100); compiles for AI200 (aic200), gated off at run time
until a device passes. Cores, HVX threads and VTCM come from the target.

`layers/decoder.py` builds the layer from 43 launches per device: the two mHC
mappings and write-backs, the two input norms, the MXFP8 and fp16 projections
and the indexer's three small ops (the `wk` matmul with its fp32 cast, the
`weights_proj` router matmul, the `k_norm` layer norm and the fp32 casts of the
activation and the pool's `ape`), the `w_uk` and `w_uv` absorb matmuls with
their transposes, `attention.glm53.dsa`, the MoE feed-forward and both
all-reduces. This op runs the same stage bodies in the same order in one
launch, as `kda_layer` does (each stage its own `@inline(.never)` function),
with the absorb products as the two device stages of `absorb.mojo` and the
indexer's small ops as stages that read the fp16 activation and weights
directly (`_head_logits_stage`, `_indexer_small_stage`), so no cast launches
remain. The partial sums are all-reduced in place by the qshmem push
collective on core 0's HVX threads; the scratch is one DDR arena the host
allocates.

A step of one token runs the decode stages above. A step of more tokens runs
the multi-token bodies in the same order and one launch (HMX GEMMs for the
projections, the indexer's pool store, scorer and select-expand bodies, the
latent store, the sparse attention over the whole row run, the batched absorb
products, and the MoE prefill bodies); the all-reduce runs once per slot-sized
piece of the payload. The host picks the entry on the token count: the prefill
bodies are their own kernel (`glm53_dsa_layer_prefill_kernel`), because the
device's per-launch preparation grows with the loaded image and a decode launch
must not pay for prefill code. A step of several sequences of one token each is
no prefill: the decode stages run over its rows, every row bit-identical to its
sequence decoded alone, through their own entries (GLM-5.3-Flash's
`glm53_dsa_layer_rows_kernel`, and `dsa_layer_kernel`'s `multi_row` for a
layer with one residual stream and a given or token-level selection).

The same stage sequence serves other DSA layers through three comptime
switches (`dsa_layer_kernel`, `dsa_layer_prefill_kernel`): mHC or one plain
residual stream, MLA's rope part rotated in the layer (query heads and latent
row, before the latent store and the attention), and the k-pooled indexer or a
selection the caller passes in. GLM-5.3-Flash is mHC, no rope, the k-pooled
indexer; its two entries above are those switches, kept as their own symbols.

With a 2048-wide selection a fourth switch, `token_indexer`, makes the layer a
"full" DSA layer of a model without pooling: it runs the token-level indexer
(`kpool` 1 of the same indexer stages: the `wk` key and its LayerNorm, the
head weights, the `wq_b` query, RoPE on both, the int8 key store, the score
and the top-2048 select) and writes the selection a later "shared" layer
reads. A prefill scores its query rows in chunks (`score_rows_for`), so the
score rows stay within the arena whatever the context.

A selection the caller passes in, or the token-level indexer writes, holds
physical rows of the latent cache (`block_id * GLM53_MLA_PAGE + offset`, -1
past the last), the B200 sparse MLA contract (`physical_indices`): a row
names a page and an offset, not a layer, so a shared layer reads a full
layer's selection on its own slot of the cache. Its attention reads no page
table, so only the token-level indexer's one merge level bounds the context.

A fifth switch, `moe`, picks the feed-forward: the MoE, or the dense SwiGLU MLP
of a model's first `first_k_dense_replace` layers on the shared expert's
operands, as `attention.glm53_kda_layer.dense` runs it. Hidden width, heads,
experts and top-k are the launch's shapes, not GLM-5.3-Flash's.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from std.bit import log2_floor
from std.math import align_up, ceildiv
from std.os import getenv
from std.time import perf_counter_ns
from std.utils import StaticTuple

from max.gpu.host import DeviceContext
from qaic_max.qshim import qshim_get_base_vtcm_addr
from qaic_max.sync import _syncht, sync_hvx_threads
from qaic_max.target import (
    is_aic100,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..attention.mha_ragged_paged import (
    _FA_PAGED_MAX_BATCH,
    _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    sparse_decode_cores_per_unit,
)
from ..gemv import gemv_kernel
from ..gemv_mxfp6 import _TILE_ROWS
from ..gemv_mxfp8 import gemv_mxfp8_kernel
from ..layer_norm import _layer_norm
from ..qshmem_allreduce import (
    QSHMEM_ALLREDUCE_MAX_ELEMS,
    _ar_require_pow2,
)
from ..matmul.device_adapter import matmul_hmx_batched_body
from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES, global_barrier
from qaic_max.dma import DMAOps
from .absorb import absorb_o_body, absorb_q_body, check_absorb_dims
from .common import NUM_COMPUTE_THREADS, split_range
from .dsa_prefill import (
    dsa_pool_store_body,
    dsa_select_expand_body,
    head_transpose_body,
    head_transpose_pad_body,
    index_head_logits_body,
    index_k_norm_body,
)
from .dsa_decode_core import (
    DsaDecodeArgs,
    _ATTN_RING,
    _max_unit_cores,
    dsa_decode_core_body,
    dsa_merge_scratch_words,
)
from .indexer import (
    glm53_index_mnp,
    glm53_index_rope_store_body,
    glm53_index_scorer_body,
    glm53_index_sel_maxc,
    glm53_scorer_units,
    GLM53_INDEX_PAGE,
    GLM53_INDEX_POOL_TOPK,
    GLM53_INDEX_SEL_MAXC,
    GLM53_INDEX_DIM,
    GLM53_INDEX_HEADS,
    GLM53_INDEX_KPOOL,
    GLM53_INDEX_SELECTION_WIDTH,
    GLM53_INDEX_TOKEN_MAX_KEYS,
    GLM53_INDEX_TOPK,
    MlaCacheRows,
    TokenPositions,
)
from .layer_trace import (
    ST_AR_A,
    ST_AR_F,
    ST_BAR_MHC_A,
    ST_BAR_MHC_F,
    ST_DSA_ABSORB_O,
    ST_DSA_ABSORB_Q,
    ST_DSA_BAR_ABSORB_O,
    ST_DSA_BAR_ABSORB_Q,
    ST_DSA_BAR_CORE,
    ST_DSA_BAR_INDEXER,
    ST_DSA_BAR_PROJ,
    ST_DSA_BAR_Q,
    ST_DSA_CORE,
    ST_DSA_GEMV_GATE,
    ST_DSA_GEMV_INDEX_Q,
    ST_DSA_GEMV_K,
    ST_DSA_GEMV_LATENT,
    ST_DSA_GEMV_O,
    ST_DSA_GEMV_Q,
    ST_DSA_GEMV_QA,
    ST_DSA_HEAD_LOGITS,
    ST_DSA_INDEXER_SMALL,
    ST_DSA_NORM_QA,
    ST_DENSE_BAR_GATE,
    ST_DENSE_BAR_SWIGLU,
    ST_DENSE_BAR_UP,
    ST_DENSE_DOWN,
    ST_DENSE_GATE,
    ST_DENSE_SWIGLU,
    ST_DENSE_UP,
    ST_MHC_MAP_A,
    ST_MHC_MAP_F,
    ST_WB_F,
    GLM53_LAYER_STAMP,
    GLM53_TRACE_BYTES,
    glm53_stamp,
    glm53_stamp_close,
    glm53_stamp_open,
)
from .layer_common import (
    PREFILL_ROWS,
    SCRATCH_ALIGN,
    F16Ptr,
    F32Ptr,
    I32Ptr,
    U8Ptr,
    U32Ptr,
    Scratch,
    allreduce_begin,
    allreduce_end,
    allreduce_phase,
    core_barrier,
    enqueue_layer,
    layer_ptr,
    gemm_fp16_stage,
    gemm_mxfp8_stage,
    gemv_mxfp8_rows,
    gemv_rows,
    max_b_scratch_bytes,
    prefetch_code_first,
    prefetch_code_rest,
    prefill_allreduce_phase,
    region,
    residual_add_stage,
    residual_rms_norm_stage,
    rms_norm_stage,
    swiglu_stage,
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
from .mla import (
    GLM53_MLA_LATENT_DIM,
    GLM53_MLA_MAX_PROMPT,
    GLM53_MLA_PAGE,
    GLM53_MLA_SELECTION_WIDTH,
    mla_rope_q_body,
    mla_sparse_body,
    mla_sparse_rope_body,
    mla_store_latent_body,
    mla_store_latent_rope_body,
)
from .moe_decode import (
    glm53_moe_decode_kernel,
    glm53_moe_rows_per_pass,
    _round_up,
    _widen_f16,
    _F16_LANES,
)
from .moe_prefill import (
    MoePrefillScratch,
    dense_ffn_body,
    dense_ffn_check,
    glm53_moe_prefill_body,
    glm53_moe_prefill_check,
)
from .router_matmul import _router_tile

comptime _LAYER_CORES: Int = DRAGONFLY_NUM_CORES
comptime _NPTR: Int = 45
"""Pointer arguments of `glm53_dsa_layer_kernel`, in signature order."""
comptime _NINT: Int = 22

comptime _LAT = GLM53_MLA_LATENT_DIM
comptime _IH = GLM53_INDEX_HEADS
comptime _ID = GLM53_INDEX_DIM
comptime _IKP = GLM53_INDEX_KPOOL
comptime _WIDTH = GLM53_INDEX_SELECTION_WIDTH
comptime _TOPK = GLM53_INDEX_POOL_TOPK
comptime _LAYER_ATTN_RING = _ATTN_RING + 1
"""K/V ring slots of the layer kernel's attention: one more than
`dsa_decode_core`'s. Offload no longer needs the rings to differ (the sync
globals are `._aic_syncpoint` names, see `pipeline._SYNC_SUFFIX`); they stay so
the decode stages' code does not change."""
comptime _PREFILL_ATTN_RING: Int = _ATTN_RING + 2
"""K/V ring slots of the prefill stage's sparse attention, kept at the value it
was compiled with."""
comptime _SINGLE_BATCH_LIVE_BLOCKS: Int = 17
"""`ceildiv(2051, 128)`: the blocks a decode unit walks at full depth."""
comptime _INDEX_SCORE_BUDGET: Int = (
    2 * DRAGONFLY_VTCM_BYTES if is_aic100() else DRAGONFLY_VTCM_BYTES
)
"""Bytes of the token-level indexer's prefill score rows in the arena,
whatever the context: every prefill launch then asks for one arena size
(`PREFILL_ROWS`), and the arena stays inside the launch's mappable window
next to the layer's weights and the cache. Past `budget / 64` keys one tile
of 16 score rows is larger, and the region is that tile."""


struct DsaLayerScratch[
    mhc: Bool = True,
    rope_dim: Int = 0,
    pooled_indexer: Bool = True,
    token_indexer: Bool = False,
    moe_ffn: Bool = True,
]:
    """The DDR arena's regions; the host sizes it and the kernel indexes it,
    both from the same dimensions and the layer's switches (see
    `dsa_layer_kernel`). A region a switch turns off is not taken (offset 0).
    Without `moe_ffn` the feed-forward is the dense MLP of width `inter`.
    A row's regions repeat `rows` times, one a decode row, except the
    MoE's, which decodes one row at a time.
    """

    var total: Int
    var attn_post: Int
    var attn_comb: Int
    var attn_mix: Int
    var attn_normed: Int
    var qa: Int
    var qr: Int
    var latent: Int
    var k_raw: Int
    var k: Int
    var gate: Int
    var head_logits: Int
    var ape: Int
    var index_q: Int
    var q: Int
    var q_latent: Int
    var o_latent: Int
    var attn_vec: Int
    var merge: Int
    var selection: Int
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
        q_lora: Int,
        heads: Int,
        qk: Int,
        v: Int,
        E: Int,
        top_k: Int,
        inter: Int,
        moe_dim: Int,
        rows: Int = 1,
    ):
        var s = Scratch()
        comptime if Self.mhc:
            self.attn_post = s.take(HC_MULT, 4)
            self.attn_comb = s.take(HC_MULT * HC_MULT, 4)
            self.attn_mix = s.take(MIX_WIDTH, 4)
        else:
            self.attn_post = 0
            self.attn_comb = 0
            self.attn_mix = 0
        self.attn_normed = s.take(rows * hidden, 2)
        self.qa = s.take(rows * q_lora, 2)
        self.qr = s.take(rows * q_lora, 2)
        self.latent = s.take(rows * (_LAT + Self.rope_dim), 2)
        comptime if Self.pooled_indexer:
            self.k_raw = s.take(_ID, 2)
            self.k = s.take(_ID, 2)
            self.gate = s.take(_ID, 2)
            self.head_logits = s.take(_IH, 4)
            self.ape = s.take(_IKP * _ID, 4)
            self.index_q = s.take(_IH * _ID, 2)
        elif Self.token_indexer:
            self.k_raw = s.take(rows * _ID, 2)
            self.k = s.take(rows * _ID, 2)
            self.gate = 0
            self.head_logits = s.take(rows * _IH, 4)
            self.ape = 0
            self.index_q = s.take(rows * _IH * _ID, 2)
        else:
            self.k_raw = 0
            self.k = 0
            self.gate = 0
            self.head_logits = 0
            self.ape = 0
            self.index_q = 0
        self.q = s.take(rows * heads * qk, 2)
        self.q_latent = s.take(rows * heads * (_LAT + Self.rope_dim), 2)
        self.o_latent = s.take(rows * heads * _LAT, 2)
        self.attn_vec = s.take(rows * heads * v, 2)
        comptime if Self.pooled_indexer:
            self.merge = s.take(dsa_merge_scratch_words(1), 4)
            self.selection = s.take(_WIDTH, 4)
        elif Self.token_indexer:
            # The selection is the layer's `selection` output.
            self.merge = s.take(dsa_merge_scratch_words[1](1), 4)
            self.selection = 0
        else:
            self.merge = 0
            self.selection = 0
        self.attn_out = s.take(rows * hidden, 2)
        comptime if Self.mhc:
            self.mid_streams = s.take(HC_MULT * hidden, 2)
            self.ffn_post = s.take(HC_MULT, 4)
            self.ffn_comb = s.take(HC_MULT * HC_MULT, 4)
            self.ffn_mix = s.take(MIX_WIDTH, 4)
        else:
            self.mid_streams = s.take(rows * hidden, 2)
            self.ffn_post = 0
            self.ffn_comb = 0
            self.ffn_mix = 0
        self.ffn_normed = s.take(rows * hidden, 2)
        self.ffn_out = s.take(rows * hidden, 2)
        comptime if Self.moe_ffn:
            var n_shared = 2 * _round_up(inter, _TILE_ROWS)
            var n_expert = 2 * _round_up(moe_dim, _TILE_ROWS)
            self.shared = s.take(hidden, 2)
            self.partials = s.take(top_k * hidden, 2)
            self.scores = s.take(E, 4)
            self.router_idx = s.take(top_k, 4)
            self.router_weight = s.take(top_k, 2)
            self.expert_start = s.take(E + 1, 4)
            self.expert_ids = s.take(E, 4)
            self.restore = s.take(top_k, 4)
            self.token_order = s.take(top_k, 4)
            self.expert_in = s.take(top_k * hidden, 2)
            self.gu_shared = s.take(n_shared, 2)
            self.gu_experts = s.take(top_k * n_expert, 2)
            self.dense_gate = 0
            self.dense_up = 0
            self.dense_act = 0
        else:
            self.shared = 0
            self.partials = 0
            self.scores = 0
            self.router_idx = 0
            self.router_weight = 0
            self.expert_start = 0
            self.expert_ids = 0
            self.restore = 0
            self.token_order = 0
            self.expert_in = 0
            self.gu_shared = 0
            self.gu_experts = 0
            self.dense_gate = s.take(rows * inter, 2)
            self.dense_up = s.take(rows * inter, 2)
            self.dense_act = s.take(rows * inter, 2)
        self.total = s.bytes


comptime FLASH_DSA_DECODE_MAX_ROWS: Int = _FA_PAGED_MAX_BATCH
"""Rows (sequences of one token each) one GLM-5.3-Flash DSA decode launch
takes (`glm53_dsa_layer_rows_kernel`): the sparse attention's batch. A step
of more rows is a prefill."""


struct FlashDsaRowsScratch:
    """The DDR arena's regions of a GLM-5.3-Flash DSA decode launch of
    `rows` rows (`_flash_dsa_layer_decode_rows`): every row region of
    `DsaLayerScratch` `rows` times, the indexer's merge and selection for
    `rows` sequences, and one `DsaLayerScratch` at `one_row` for the MoE,
    which decodes one row at a time."""

    var total: Int
    var attn_post: Int
    var attn_comb: Int
    var attn_collapsed: Int
    var attn_normed: Int
    var qa: Int
    var qr: Int
    var latent: Int
    var k_raw: Int
    var k: Int
    var gate: Int
    var head_logits: Int
    var ape: Int
    var index_q: Int
    var q: Int
    var q_latent: Int
    var o_latent: Int
    var attn_vec: Int
    var merge: Int
    var selection: Int
    var attn_out: Int
    var mid_streams: Int
    var ffn_post: Int
    var ffn_comb: Int
    var ffn_collapsed: Int
    var ffn_normed: Int
    var ffn_out: Int
    var one_row: Int

    def __init__(
        out self,
        rows: Int,
        hidden: Int,
        q_lora: Int,
        heads: Int,
        qk: Int,
        v: Int,
        E: Int,
        top_k: Int,
        inter: Int,
        moe_dim: Int,
    ):
        var s = Scratch()
        self.attn_post = s.take(rows * HC_MULT, 4)
        self.attn_comb = s.take(rows * HC_MULT * HC_MULT, 4)
        self.attn_collapsed = s.take(rows * hidden, 2)
        self.attn_normed = s.take(rows * hidden, 2)
        self.qa = s.take(rows * q_lora, 2)
        self.qr = s.take(rows * q_lora, 2)
        self.latent = s.take(rows * _LAT, 2)
        self.k_raw = s.take(rows * _ID, 2)
        self.k = s.take(rows * _ID, 2)
        self.gate = s.take(rows * _ID, 2)
        self.head_logits = s.take(rows * _IH, 4)
        self.ape = s.take(_IKP * _ID, 4)
        self.index_q = s.take(rows * _IH * _ID, 2)
        self.q = s.take(rows * heads * qk, 2)
        self.q_latent = s.take(rows * heads * _LAT, 2)
        self.o_latent = s.take(rows * heads * _LAT, 2)
        self.attn_vec = s.take(rows * heads * v, 2)
        self.merge = s.take(dsa_merge_scratch_words(rows), 4)
        self.selection = s.take(rows * _WIDTH, 4)
        self.attn_out = s.take(rows * hidden, 2)
        self.mid_streams = s.take(rows * HC_MULT * hidden, 2)
        self.ffn_post = s.take(rows * HC_MULT, 4)
        self.ffn_comb = s.take(rows * HC_MULT * HC_MULT, 4)
        self.ffn_collapsed = s.take(rows * hidden, 2)
        self.ffn_normed = s.take(rows * hidden, 2)
        self.ffn_out = s.take(rows * hidden, 2)
        self.one_row = s.bytes
        s.bytes += align_up(
            DsaLayerScratch(
                hidden, q_lora, heads, qk, v, E, top_k, inter, moe_dim
            ).total,
            SCRATCH_ALIGN,
        )
        self.total = s.bytes


struct DsaPrefillScratch[
    mhc: Bool = True,
    rope_dim: Int = 0,
    pooled_indexer: Bool = True,
    token_indexer: Bool = False,
    moe_ffn: Bool = True,
]:
    """The prefill arena's regions for `rows` rows; `mnp` is the score rows'
    stride and `bsc` the shared B grid's bytes. `moe` holds
    `MoePrefillScratch`, or without `moe_ffn` the dense MLP's `[rows, inter]`
    activated rows. The switches are `DsaLayerScratch`'s. The token
    indexer scores `score_rows` query rows at a time: its score rows come
    last, so the arena without them is `total` at `score_rows` 0."""

    var total: Int
    var attn_post: Int
    var attn_comb: Int
    var attn_collapsed: Int
    var attn_normed: Int
    var qa: Int
    var qr: Int
    var latent: Int
    var k_raw: Int
    var k: Int
    var gate: Int
    var qs: Int
    var index_q: Int
    var q: Int
    var q_h: Int
    var q_lat_h: Int
    var q_latent: Int
    var o_latent: Int
    var o_lat_h: Int
    var vec_h: Int
    var attn_vec: Int
    var scores: Int
    var selection: Int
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
        q_lora: Int,
        heads: Int,
        qk: Int,
        v: Int,
        E: Int,
        top_k: Int,
        inter: Int,
        moe_dim: Int,
        mnp: Int,
        bsc: Int,
        score_rows: Int = 0,
    ):
        var s = Scratch()
        comptime if Self.mhc:
            self.attn_post = s.take(rows * HC_MULT, 4)
            self.attn_comb = s.take(rows * HC_MULT * HC_MULT, 4)
            self.attn_collapsed = s.take(rows * hidden, 2)
        else:
            self.attn_post = 0
            self.attn_comb = 0
            self.attn_collapsed = 0
        self.attn_normed = s.take(rows * hidden, 2)
        self.qa = s.take(rows * q_lora, 2)
        self.qr = s.take(rows * q_lora, 2)
        self.latent = s.take(rows * (_LAT + Self.rope_dim), 2)
        comptime if Self.pooled_indexer:
            self.k_raw = s.take(rows * _ID, 2)
            self.k = s.take(rows * _ID, 2)
            self.gate = s.take(rows * _ID, 2)
            self.qs = s.take(rows * _IH, 4)
            self.index_q = s.take(rows * _IH * _ID, 2)
        elif Self.token_indexer:
            self.k_raw = s.take(rows * _ID, 2)
            self.k = s.take(rows * _ID, 2)
            self.gate = 0
            self.qs = s.take(rows * _IH, 4)
            self.index_q = s.take(rows * _IH * _ID, 2)
        else:
            self.k_raw = 0
            self.k = 0
            self.gate = 0
            self.qs = 0
            self.index_q = 0
        self.q = s.take(rows * heads * qk, 2)
        self.q_h = s.take(rows * heads * (qk - Self.rope_dim), 2)
        self.q_lat_h = s.take(rows * heads * _LAT, 2)
        self.q_latent = s.take(rows * heads * (_LAT + Self.rope_dim), 2)
        self.o_latent = s.take(rows * heads * _LAT, 2)
        self.o_lat_h = s.take(rows * heads * _LAT, 2)
        self.vec_h = s.take(rows * heads * v, 2)
        self.attn_vec = s.take(rows * heads * v, 2)
        comptime if Self.pooled_indexer:
            self.scores = s.take(rows * mnp, 4)
            self.selection = s.take(rows * _WIDTH, 4)
        else:
            self.scores = 0
            self.selection = 0
        self.attn_out = s.take(rows * hidden, 2)
        comptime if Self.mhc:
            self.mid_streams = s.take(rows * HC_MULT * hidden, 2)
            self.ffn_post = s.take(rows * HC_MULT, 4)
            self.ffn_comb = s.take(rows * HC_MULT * HC_MULT, 4)
            self.ffn_collapsed = s.take(rows * hidden, 2)
        else:
            self.mid_streams = s.take(rows * hidden, 2)
            self.ffn_post = 0
            self.ffn_comb = 0
            self.ffn_collapsed = 0
        self.ffn_normed = s.take(rows * hidden, 2)
        self.ffn_out = s.take(rows * hidden, 2)
        self.b_scratch = s.take(bsc, 1)
        self.moe = s.bytes
        comptime if Self.moe_ffn:
            s.bytes += align_up(
                MoePrefillScratch(rows, E, top_k, hidden, inter, moe_dim).total,
                SCRATCH_ALIGN,
            )
        else:
            _ = s.take(rows * inter, 2)
        comptime if Self.token_indexer:
            self.scores = s.take(score_rows * mnp, 4)
        self.total = s.bytes


@inline(.never)
def _prefill_sparse_stage[
    num_cores: Int, num_heads: Int
](
    q: F16Ptr,
    latent_cache: F16Ptr,
    output: F16Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    latent_lut: U32Ptr,
    latent_max_pages: Int,
    latent_layers: Int,
    layer_idx: Int,
    batch: Int,
    scale: Float16,
    selection: I32Ptr,
    unit: Int,
):
    """`mla_sparse_body` at the cores per unit the host chose for this row
    count (`mla_sparse_attention`'s rule), on the prefill ring. At one core
    per unit, the rows that select every position they see share passes of
    as many tokens as the kernel's verify tiles hold."""
    comptime for e in range(log2_floor(num_cores) + 1):
        comptime g = 1 << e
        if unit == g:
            mla_sparse_body[
                num_cores,
                num_heads,
                0 if g == num_cores else g,
                _PREFILL_ATTN_RING,
                GLM53_MLA_MAX_PROMPT if g == 1 else 1,
            ](
                q,
                latent_cache,
                output,
                row_offsets,
                cache_lengths,
                latent_lut,
                latent_max_pages,
                latent_layers,
                UInt32(layer_idx),
                batch,
                scale,
                selection,
            )


@inline(.never)
def _head_logits_stage[
    num_cores: Int
](logits: F32Ptr, x: F16Ptr, weight: F16Ptr, hidden: Int, heads: Int):
    """`logits[j] = x . weight[j]` in fp32 over the indexer's `heads` head
    weights, from the fp16 activation and weights widened in VTCM: the
    router matmul's dot product (`_router_tile`) on the operands the separate
    op gets from two cast launches. Each core takes a slice of the heads. HVX
    threads only."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var head_range = split_range(Int(npu_core_idx()), heads, cores)
    var j0 = head_range[0]
    var width = head_range[1] - j0
    if width <= 0:
        return

    var vtcm = VTCMAllocator()
    var w32 = vtcm.alloc[Float32](width * hidden)
    var x32 = vtcm.alloc[Float32](hidden)
    var w16 = vtcm.alloc[Float16](width * hidden)
    var x16 = vtcm.alloc[Float16](hidden)
    var out_v = vtcm.alloc[Float32](width)

    if tid == 0:
        var h_w = DMAOps.submit_2d_unsafe(
            UInt32(0),
            weight.unsafe_offset(j0 * hidden).unsafe_bitcast[UInt8](),
            w16.unsafe_bitcast[UInt8](),
            UInt32(width),
            UInt32(hidden * 2),
            UInt32(hidden * 2),
            UInt32(hidden * 2),
            True,
            0,
        )
        var h_x = DMAOps.submit_linear_copy(
            UInt32(0),
            x.unsafe_bitcast[UInt8](),
            hidden * 2,
            x16.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(h_w)
        _ = DMAOps.wait(h_x)
    sync_hvx_threads(UInt32(tid))

    var w_vecs = split_range(
        tid, width * hidden // _F16_LANES, NUM_COMPUTE_THREADS
    )
    _widen_f16(w32, w16, w_vecs[0] * _F16_LANES, w_vecs[1] * _F16_LANES)
    var x_vecs = split_range(tid, hidden // _F16_LANES, NUM_COMPUTE_THREADS)
    _widen_f16(x32, x16, x_vecs[0] * _F16_LANES, x_vecs[1] * _F16_LANES)
    sync_hvx_threads(UInt32(tid))

    var mine = split_range(tid, width, NUM_COMPUTE_THREADS)
    _router_tile(x32, w32, out_v, hidden, width, mine[0], mine[1])
    sync_hvx_threads(UInt32(tid))

    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(0),
                out_v.unsafe_bitcast[UInt8](),
                width * 4,
                logits.unsafe_offset(j0).unsafe_bitcast[UInt8](),
                0,
            )
        )


@inline(.never)
def _indexer_small_stage[
    num_cores: Int
](
    k: F16Ptr,
    ape32: F32Ptr,
    k_raw: F16Ptr,
    gamma: F16Ptr,
    beta: F16Ptr,
    ape16: F16Ptr,
):
    """The indexer's two vectors on core 1's first HVX thread (core 0 runs the
    `q_a` norm meanwhile): `k =
    fp16(layer_norm_f32(fp32(k_raw)) * gamma + beta)`, the graph's `k_norm`
    over the `wk` projection, in the layer-norm kernel's own fp32 body, and
    `ape32 = fp32(ape16)`, the pool position bias the cache ops take in fp32.
    A few KiB, which a transfer in and out covers without a cross-core split.
    """
    if Int(npu_core_idx()) != 1 % num_cores or Int(npu_thread_idx()) != 0:
        return
    comptime lanes = 64
    comptime ape_len = _IKP * _ID
    var vtcm = VTCMAllocator()
    var x16 = vtcm.alloc[Float16](_ID)
    var g16 = vtcm.alloc[Float16](_ID)
    var b16 = vtcm.alloc[Float16](_ID)
    var a16 = vtcm.alloc[Float16](ape_len)
    var x32 = vtcm.alloc[Float32](_ID)
    var g32 = vtcm.alloc[Float32](_ID)
    var b32 = vtcm.alloc[Float32](_ID)
    var o32 = vtcm.alloc[Float32](_ID)
    var o16 = vtcm.alloc[Float16](_ID)
    var a32 = vtcm.alloc[Float32](ape_len)
    var h0 = DMAOps.submit_linear_copy(
        UInt32(0),
        k_raw.unsafe_bitcast[UInt8](),
        _ID * 2,
        x16.unsafe_bitcast[UInt8](),
        0,
    )
    var h1 = DMAOps.submit_linear_copy(
        UInt32(0),
        gamma.unsafe_bitcast[UInt8](),
        _ID * 2,
        g16.unsafe_bitcast[UInt8](),
        0,
    )
    var h2 = DMAOps.submit_linear_copy(
        UInt32(0),
        beta.unsafe_bitcast[UInt8](),
        _ID * 2,
        b16.unsafe_bitcast[UInt8](),
        0,
    )
    var h3 = DMAOps.submit_linear_copy(
        UInt32(0),
        ape16.unsafe_bitcast[UInt8](),
        ape_len * 2,
        a16.unsafe_bitcast[UInt8](),
        0,
    )
    _ = DMAOps.wait(h0)
    _ = DMAOps.wait(h1)
    _ = DMAOps.wait(h2)
    _ = DMAOps.wait(h3)
    for i in range(0, _ID, lanes):
        x32.unsafe_store[width=lanes](
            i, x16.unsafe_load[width=lanes](i).cast[DType.float32]()
        )
        g32.unsafe_store[width=lanes](
            i, g16.unsafe_load[width=lanes](i).cast[DType.float32]()
        )
        b32.unsafe_store[width=lanes](
            i, b16.unsafe_load[width=lanes](i).cast[DType.float32]()
        )
    for i in range(0, ape_len, lanes):
        a32.unsafe_store[width=lanes](
            i, a16.unsafe_load[width=lanes](i).cast[DType.float32]()
        )
    _layer_norm[DType.float32](
        o32, x32, g32, b32, 1, _ID, Float32(1e-5), UInt32(0)
    )
    for i in range(0, _ID, lanes):
        o16.unsafe_store[width=lanes](
            i, o32.unsafe_load[width=lanes](i).cast[DType.float16]()
        )
    var h4 = DMAOps.submit_linear_copy(
        UInt32(0),
        o16.unsafe_bitcast[UInt8](),
        _ID * 2,
        k.unsafe_bitcast[UInt8](),
        0,
    )
    var h5 = DMAOps.submit_linear_copy(
        UInt32(0),
        a32.unsafe_bitcast[UInt8](),
        ape_len * 4,
        ape32.unsafe_bitcast[UInt8](),
        0,
    )
    _ = DMAOps.wait(h4)
    _ = DMAOps.wait(h5)


def _max_unit_cores_for(num_cores: Int, width: Int) -> Int:
    """The most cores per unit a decode launch's sparse attention takes over a
    selection of `width` positions: one row walking all of it."""
    return sparse_decode_cores_per_unit(
        1, 1, ceildiv(width, GLM53_MLA_PAGE), num_cores, True
    )


@inline(.never)
def _sparse_rope_stage[
    num_cores: Int,
    num_heads: Int,
    attn_ring: Int,
    pack: Int,
    rope_dim: Int,
    width: Int,
    max_unit: Int,
](
    q: F16Ptr,
    latent_cache: F16Ptr,
    output: F16Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    latent_lut: U32Ptr,
    latent_max_pages: Int,
    latent_layers: Int,
    layer_idx: Int,
    batch: Int,
    scale: Float16,
    selection: I32Ptr,
    unit: Int,
):
    """`mla_sparse_rope_body` over a given selection, at the cores per unit
    the host chose (at most `max_unit`). At one core per unit the rows that
    select every position they see share passes of `pack` tokens."""
    comptime for e in range(log2_floor(max_unit) + 1):
        comptime g = 1 << e
        if unit == g:
            mla_sparse_rope_body[
                num_cores,
                num_heads,
                0 if g == num_cores else g,
                attn_ring,
                pack if g == 1 else 1,
                rope_dim,
                width,
            ](
                q,
                latent_cache,
                output,
                row_offsets,
                cache_lengths,
                latent_lut,
                latent_max_pages,
                latent_layers,
                UInt32(layer_idx),
                batch,
                scale,
                selection,
            )


@always_inline
def _latent_store_stage[
    num_cores: Int, rope_dim: Int
](
    latent: F16Ptr,
    gamma: F16Ptr,
    latent_cache: F16Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    latent_lut: U32Ptr,
    latent_max_pages: Int,
    latent_layers: Int,
    layer_idx: Int,
    batch: Int,
    tokens: Int,
    epsilon: Float32,
    freqs: F16Ptr,
):
    """The new tokens' latent rows into the cache: `mla_store_latent_body`,
    or with a rope part its rope variant."""
    comptime if rope_dim == 0:
        mla_store_latent_body[num_cores](
            latent,
            gamma,
            latent_cache,
            row_offsets,
            cache_lengths,
            latent_lut,
            latent_max_pages,
            latent_layers,
            layer_idx,
            batch,
            tokens,
            _LAT,
            epsilon,
        )
    else:
        mla_store_latent_rope_body[num_cores, rope_dim](
            latent,
            gamma,
            latent_cache,
            row_offsets,
            cache_lengths,
            latent_lut,
            latent_max_pages,
            latent_layers,
            layer_idx,
            batch,
            tokens,
            _LAT,
            epsilon,
            freqs,
        )


@always_inline
def _plain_residual_barrier[num_cores: Int](n_ranks: Int):
    """Orders a sublayer's output projection before the residual add that
    reads it on other cores: the all-reduce's own last barrier does this
    when there is more than one rank."""
    if n_ranks <= 1:
        global_barrier[num_cores]()


comptime DSA_DECODE_ROWS_LIMIT: Int = _FA_PAGED_MAX_BATCH
"""Most rows (sequences of one token each) the decode entry can take in one
launch: the sparse attention's batch."""
# TODO(mgoli): raise to DSA_DECODE_ROWS_LIMIT once the MoE decode runs several
# rows at about the one-row pass's cost per expert (the batched MXFP4 fold).
# Each row now costs a whole MoE and indexer pass, so larger steps go to the
# prefill entry.
comptime DSA_DECODE_MAX_ROWS: Int = 2
"""Most rows the decode entry takes by default; a step of more rows runs the
prefill entry."""


@always_inline
def _gemv_mxfp8_rows[
    num_cores: Int, multi_row: Bool
](C: F16Ptr, A: F16Ptr, B: U8Ptr, K: Int, N: Int, rows: Int):
    """`gemv_mxfp8_kernel` for one row; with `multi_row`, `gemv_mxfp8_rows`
    over `rows`."""
    comptime if multi_row:
        gemv_mxfp8_rows[num_cores](C, A, B, K, N, rows)
    else:
        gemv_mxfp8_kernel[num_cores](C, A, B, K, N)


@always_inline
def _gemv_rows[
    num_cores: Int, multi_row: Bool
](C: F16Ptr, A: F16Ptr, B: F16Ptr, K: Int, N: Int, rows: Int):
    """`gemv_kernel` for one row; with `multi_row`, `gemv_rows` over `rows`."""
    comptime if multi_row:
        gemv_rows[num_cores](C, A, B, K, N, rows)
    else:
        gemv_kernel[num_cores](C, A, B, K, N)


@inline(.never)
def _dsa_core_stage[
    num_cores: Int, num_heads: Int
](a: DsaDecodeArgs, scale: Float16, unit: Int):
    """`dsa_decode_core_body` at the cores per unit the host chose for this
    launch, over the unit counts `dsa_decode_core` compiles, with the layer
    kernel's own ring depth."""
    comptime max_unit = _max_unit_cores(num_cores)
    comptime for e in range(log2_floor(max_unit) + 1):
        comptime g = 1 << e
        if unit == g:
            # All cores on one unit is the attention kernel's default
            # distribution (0).
            dsa_decode_core_body[
                num_cores,
                num_heads,
                0 if g == num_cores else g,
                _LAYER_ATTN_RING,
            ](a, scale)


comptime _ROWS_META = 1024
"""VTCM bytes from the base of a score-row chunk's request bounds
(`_chunk_rows_stage`): past the HMX bias init and below the scorer's and the
select's layouts, which start at 4096."""
comptime _ROWS_META_CL = _ROWS_META + 256


@inline(.never)
def _chunk_rows_stage(
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    first: Int,
    rows: Int,
):
    """Rows `[first, first + rows)` of the step as a step of their own, in
    this core's VTCM at `_ROWS_META`: each request's row offsets clipped to
    the chunk, and its cache length grown by its rows before the chunk, so the
    scorer and the select see each chunk row at its position. Thread 0."""
    if Int(npu_thread_idx()) != 0:
        return
    var base = Int(qshim_get_base_vtcm_addr())
    var iro = U32Ptr(unsafe_from_address=base + _ROWS_META)
    var cl = U32Ptr(unsafe_from_address=base + _ROWS_META_CL)
    for b in range(batch + 1):
        var at = Int(row_offsets.unsafe_load(b)) - first
        iro.unsafe_store(b, UInt32(min(max(at, 0), rows)))
    for b in range(batch):
        var before = first - Int(row_offsets.unsafe_load(b))
        cl.unsafe_store(
            b, UInt32(Int(cache_lengths.unsafe_load(b)) + max(before, 0))
        )
    _syncht()


@always_inline
def _token_index_rows[
    num_cores: Int
](
    scores: F32Ptr,
    selection: I32Ptr,
    index_q: F16Ptr,
    qs: F32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    index_lut: U32Ptr,
    row_offsets: U32Ptr,
    cache_lengths: U32Ptr,
    batch: Int,
    tokens: Int,
    index_max_pages: Int,
    index_layers: Int,
    layer_idx: Int,
    mnp: Int,
    score_rows: Int,
    scorer_n: Int,
    nch: Int,
    q_tiles: Int,
    cores: Int,
    latent_lut: U32Ptr,
    latent_max_pages: Int,
    latent_blocks: Int,
):
    """The token-level indexer's score and select over the step's rows,
    `score_rows` rows at a time, so the score rows (`[score_rows, mnp]` fp32)
    stay within the arena whatever the context: per chunk the scorer (when
    some row sees more than 2048 keys; `scorer_n` 0 otherwise) and the
    top-2048 select into the chunk's rows of `selection`, as physical rows
    of the latent cache (page table `latent_lut`, `latent_blocks` blocks: a
    key on an unmapped page is -1). The keys and the rotated
    queries are in the cache and `index_q` already."""
    var base = Int(qshim_get_base_vtcm_addr())
    var iro = U32Ptr(unsafe_from_address=base + _ROWS_META)
    var cl = U32Ptr(unsafe_from_address=base + _ROWS_META_CL)
    for first in range(0, tokens, score_rows):
        var rows = min(score_rows, tokens - first)
        _chunk_rows_stage(row_offsets, cache_lengths, batch, first, rows)
        core_barrier()
        var q = index_q.unsafe_offset(first * _IH * _ID)
        var w = qs.unsafe_offset(first * _IH)
        if scorer_n == 32:
            glm53_index_scorer_body[32, 1](
                scores,
                mnp,
                q,
                w,
                k_blocks,
                k_scales,
                index_lut,
                iro,
                cl,
                batch,
                index_max_pages,
                index_layers,
                layer_idx,
                nch,
                q_tiles,
                cores,
            )
            global_barrier[num_cores]()
        elif scorer_n == 512:
            glm53_index_scorer_body[512, 1](
                scores,
                mnp,
                q,
                w,
                k_blocks,
                k_scales,
                index_lut,
                iro,
                cl,
                batch,
                index_max_pages,
                index_layers,
                layer_idx,
                nch,
                q_tiles,
                cores,
            )
            global_barrier[num_cores]()
        dsa_select_expand_body[num_cores, glm53_index_sel_maxc(1), 1](
            scores,
            selection.unsafe_offset(first * GLM53_INDEX_TOPK),
            iro,
            cl,
            batch,
            rows,
            mnp,
            MlaCacheRows(Int(latent_lut), latent_max_pages, latent_blocks),
        )
        global_barrier[num_cores]()


# Inlined into its entry: as a call it forwards ~70 stack arguments, which the
# compiler copies with an HVX `vmemu` in the entry's prologue, and a thread
# without an HVX context (the DMA/HMX ones) stalls on it
# (`kda_layer._kda_layer_prefill`, `test_qaic_hvx_fn_attribute`).
@always_inline
def _dsa_layer_prefill[
    num_cores: Int,
    num_heads: Int,
    qk: Int,
    v: Int,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    attn_scale: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
    qs_head_scale: Float32,
    qs_dim_scale: Float32,
    mhc: Bool,
    rope_dim: Int,
    selection_width: Int,
    token_indexer: Bool,
    moe: Bool,
    swiglu_clamp: Bool = True,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_qa: U8Ptr,
    w_kva: U8Ptr,
    qa_gamma: F16Ptr,
    kva_gamma: F16Ptr,
    w_wk: F16Ptr,
    w_gate: F16Ptr,
    w_wp: F16Ptr,
    kn_gamma: F16Ptr,
    kn_beta: F16Ptr,
    ape16: F16Ptr,
    w_wqb: F16Ptr,
    w_qb: U8Ptr,
    kv_b: F16Ptr,
    w_o: U8Ptr,
    latent_cache: F16Ptr,
    cache_lengths: U32Ptr,
    latent_lut: U32Ptr,
    row_offsets: U32Ptr,
    tail_ring: F16Ptr,
    slot_idx: U32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    index_lut: U32Ptr,
    index_cache_lengths: U32Ptr,
    pool_row_offsets: U32Ptr,
    first_pool: I32Ptr,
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
    selection_in: I32Ptr,
    freqs: F16Ptr,
    hidden: Int,
    q_lora: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    latent_max_pages: Int,
    latent_layers: Int,
    index_max_pages: Int,
    index_layers: Int,
    layer_idx: Int,
    unit: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    mnp: Int,
    prefill_unit: Int,
    scorer_n: Int,
    nch: Int,
    q_tiles: Int,
    score_rows: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
    latent_blocks: Int = 0,
):
    """The multi-token layer: the decode kernel's stages in the same order,
    each as its prefill body over `tokens` rows. A barrier separates two
    stages where the later one reads what another core wrote, and two GEMMs
    that may share the prepacked-B scratch."""
    comptime pooled = selection_width == 0
    comptime nope = qk - rope_dim
    var p = DsaPrefillScratch[mhc, rope_dim, pooled, token_indexer, moe](
        rows_cap,
        hidden,
        q_lora,
        num_heads,
        qk,
        v,
        E,
        TOP_K,
        inter,
        moe_dim,
        mnp,
        b_scratch_bytes,
        score_rows,
    )
    comptime heads = num_heads
    var attn_post = region[Float32](arena, p.attn_post)
    var attn_comb = region[Float32](arena, p.attn_comb)
    var attn_collapsed = region[Float16](arena, p.attn_collapsed)
    var attn_normed = region[Float16](arena, p.attn_normed)
    var qa = region[Float16](arena, p.qa)
    var qr = region[Float16](arena, p.qr)
    var latent = region[Float16](arena, p.latent)
    var k_raw = region[Float16](arena, p.k_raw)
    var k = region[Float16](arena, p.k)
    var gate = region[Float16](arena, p.gate)
    var qs = region[Float32](arena, p.qs)
    var index_q = region[Float16](arena, p.index_q)
    var q = region[Float16](arena, p.q)
    var q_h = region[Float16](arena, p.q_h)
    var q_lat_h = region[Float16](arena, p.q_lat_h)
    var q_latent = region[Float16](arena, p.q_latent)
    var o_latent = region[Float16](arena, p.o_latent)
    var o_lat_h = region[Float16](arena, p.o_lat_h)
    var vec_h = region[Float16](arena, p.vec_h)
    var attn_vec = region[Float16](arena, p.attn_vec)
    var scores = region[Float32](arena, p.scores)
    var selection = region[Int32](arena, p.selection)
    var attn_out = region[Float16](arena, p.attn_out)
    var mid_streams = region[Float16](arena, p.mid_streams)
    var ffn_post = region[Float32](arena, p.ffn_post)
    var ffn_comb = region[Float32](arena, p.ffn_comb)
    var ffn_collapsed = region[Float16](arena, p.ffn_collapsed)
    var ffn_normed = region[Float16](arena, p.ffn_normed)
    var ffn_out = region[Float16](arena, p.ffn_out)
    var bsc = region[UInt8](arena, p.b_scratch)
    var payload = tokens * hidden * 2
    var cores = min(num_cores, Int(npu_num_cores()))

    # Attention site.
    comptime if mhc:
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
    else:
        rms_norm_stage[num_cores, False, rms_norm_eps](
            streams, attn_normed, a_gamma, tokens, hidden
        )
    global_barrier[num_cores]()
    gemm_mxfp8_stage[num_cores](qa, attn_normed, w_qa, tokens, hidden, q_lora)
    global_barrier[num_cores]()
    gemm_mxfp8_stage[num_cores](
        latent, attn_normed, w_kva, tokens, hidden, _LAT + rope_dim
    )
    global_barrier[num_cores]()
    comptime if pooled:
        gemm_fp16_stage[num_cores](
            k_raw, attn_normed, w_wk, bsc, tokens, hidden, _ID
        )
        global_barrier[num_cores]()
        gemm_fp16_stage[num_cores](
            gate, attn_normed, w_gate, bsc, tokens, hidden, _ID
        )
        global_barrier[num_cores]()
        index_head_logits_body[num_cores](
            qs,
            attn_normed,
            w_wp,
            tokens,
            hidden,
            _IH,
            qs_head_scale,
            qs_dim_scale,
        )
        global_barrier[num_cores]()
    elif token_indexer:
        gemm_fp16_stage[num_cores](
            k_raw, attn_normed, w_wk, bsc, tokens, hidden, _ID
        )
        global_barrier[num_cores]()
        index_head_logits_body[num_cores](
            qs,
            attn_normed,
            w_wp,
            tokens,
            hidden,
            _IH,
            qs_head_scale,
            qs_dim_scale,
        )
        global_barrier[num_cores]()
    rms_norm_stage[num_cores, False, epsilon](qa, qr, qa_gamma, tokens, q_lora)
    global_barrier[num_cores]()
    comptime if pooled or token_indexer:
        index_k_norm_body[num_cores](k, k_raw, kn_gamma, kn_beta, tokens)
        global_barrier[num_cores]()
        gemm_fp16_stage[num_cores](
            index_q, qr, w_wqb, bsc, tokens, q_lora, _IH * _ID
        )
        global_barrier[num_cores]()
    gemm_mxfp8_stage[num_cores](q, qr, w_qb, tokens, q_lora, heads * qk)
    global_barrier[num_cores]()
    comptime if not pooled:
        _latent_store_stage[num_cores, rope_dim](
            latent,
            kva_gamma,
            latent_cache,
            row_offsets,
            cache_lengths,
            latent_lut,
            latent_max_pages,
            latent_layers,
            layer_idx,
            batch,
            tokens,
            epsilon,
            freqs,
        )
        global_barrier[num_cores]()
        comptime if token_indexer:
            glm53_index_rope_store_body(
                index_q,
                k,
                freqs,
                row_offsets,
                cache_lengths,
                k_blocks,
                k_scales,
                index_lut,
                batch,
                index_max_pages,
                index_layers * GLM53_INDEX_PAGE * _ID,
                layer_idx * GLM53_INDEX_PAGE * _ID,
                index_layers * GLM53_INDEX_PAGE * 2,
                layer_idx * GLM53_INDEX_PAGE * 2,
                cores,
            )
            global_barrier[num_cores]()
            _token_index_rows[num_cores](
                scores,
                selection_in,
                index_q,
                qs,
                k_blocks,
                k_scales,
                index_lut,
                row_offsets,
                cache_lengths,
                batch,
                tokens,
                index_max_pages,
                index_layers,
                layer_idx,
                mnp,
                score_rows,
                scorer_n,
                nch,
                q_tiles,
                cores,
                latent_lut,
                latent_max_pages,
                latent_blocks,
            )
    else:
        dsa_pool_store_body[num_cores, DType.float16](
            k,
            gate,
            ape16,
            tail_ring,
            slot_idx,
            index_cache_lengths,
            row_offsets,
            pool_row_offsets,
            first_pool,
            k_blocks,
            k_scales,
            index_lut,
            batch,
            index_max_pages,
            index_layers,
            layer_idx,
        )
        global_barrier[num_cores]()
        mla_store_latent_body[num_cores](
            latent,
            kva_gamma,
            latent_cache,
            row_offsets,
            cache_lengths,
            latent_lut,
            latent_max_pages,
            latent_layers,
            layer_idx,
            batch,
            tokens,
            _LAT,
            epsilon,
        )
        global_barrier[num_cores]()
        if scorer_n == 32:
            glm53_index_scorer_body[32](
                scores,
                mnp,
                index_q,
                qs,
                k_blocks,
                k_scales,
                index_lut,
                row_offsets,
                index_cache_lengths,
                batch,
                index_max_pages,
                index_layers,
                layer_idx,
                nch,
                q_tiles,
                cores,
            )
            global_barrier[num_cores]()
        elif scorer_n == 512:
            glm53_index_scorer_body[512](
                scores,
                mnp,
                index_q,
                qs,
                k_blocks,
                k_scales,
                index_lut,
                row_offsets,
                index_cache_lengths,
                batch,
                index_max_pages,
                index_layers,
                layer_idx,
                nch,
                q_tiles,
                cores,
            )
            global_barrier[num_cores]()
        dsa_select_expand_body[num_cores](
            scores,
            selection,
            row_offsets,
            index_cache_lengths,
            batch,
            tokens,
            mnp,
            TokenPositions(),
        )
        global_barrier[num_cores]()
    comptime if rope_dim == 0:
        head_transpose_body[num_cores, True](q_h, q, tokens, heads, qk)
    else:
        head_transpose_pad_body[num_cores, True, rope_dim](
            q_h, q, tokens, heads, nope
        )
        core_barrier()
        mla_rope_q_body[num_cores, rope_dim](
            q,
            q_latent,
            freqs,
            row_offsets,
            cache_lengths,
            tokens,
            heads,
            qk,
            _LAT,
        )
    global_barrier[num_cores]()
    matmul_hmx_batched_body[.float16, num_cores, False](
        q_lat_h.unsafe_bitcast[UInt8](),
        q_h.unsafe_bitcast[UInt8](),
        kv_b.unsafe_bitcast[UInt8](),
        heads,
        tokens,
        nope,
        _LAT,
        tokens * nope,
        (nope + v) * _LAT,
        tokens * _LAT,
        bsc,
    )
    global_barrier[num_cores]()
    comptime if rope_dim == 0:
        head_transpose_body[num_cores, False](
            q_latent, q_lat_h, tokens, heads, _LAT
        )
    else:
        head_transpose_pad_body[num_cores, False, rope_dim](
            q_latent, q_lat_h, tokens, heads, _LAT
        )
    global_barrier[num_cores]()
    comptime if pooled:
        _prefill_sparse_stage[num_cores, num_heads](
            q_latent,
            latent_cache,
            o_latent,
            row_offsets,
            cache_lengths,
            latent_lut,
            latent_max_pages,
            latent_layers,
            layer_idx,
            batch,
            attn_scale.cast[DType.float16](),
            selection,
            prefill_unit,
        )
    else:
        _sparse_rope_stage[
            num_cores,
            num_heads,
            _PREFILL_ATTN_RING,
            GLM53_MLA_MAX_PROMPT,
            rope_dim,
            selection_width,
            num_cores,
        ](
            q_latent,
            latent_cache,
            o_latent,
            row_offsets,
            cache_lengths,
            latent_lut,
            latent_max_pages,
            latent_layers,
            layer_idx,
            batch,
            attn_scale.cast[DType.float16](),
            selection_in,
            prefill_unit,
        )
    global_barrier[num_cores]()
    head_transpose_body[num_cores, True](o_lat_h, o_latent, tokens, heads, _LAT)
    global_barrier[num_cores]()
    matmul_hmx_batched_body[.float16, num_cores, True](
        vec_h.unsafe_bitcast[UInt8](),
        o_lat_h.unsafe_bitcast[UInt8](),
        kv_b.unsafe_offset(nope * _LAT).unsafe_bitcast[UInt8](),
        heads,
        tokens,
        _LAT,
        v,
        tokens * _LAT,
        (nope + v) * _LAT,
        tokens * v,
        bsc,
    )
    global_barrier[num_cores]()
    head_transpose_body[num_cores, False](attn_vec, vec_h, tokens, heads, v)
    global_barrier[num_cores]()
    gemm_mxfp8_stage[num_cores](
        attn_out, attn_vec, w_o, tokens, heads * v, hidden
    )
    prefill_allreduce_phase[num_cores](
        attn_out, payload, n_ranks, data, tcm, signals
    )
    comptime if mhc:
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
    else:
        _plain_residual_barrier[num_cores](n_ranks)
        # Feed-forward site: `mid_streams` holds `h = x + attn`.
        residual_rms_norm_stage[num_cores, False, rms_norm_eps](
            ffn_normed, mid_streams, attn_out, streams, f_gamma, tokens, hidden
        )
    global_barrier[num_cores]()
    comptime if moe:
        var m = MoePrefillScratch(rows_cap, E, TOP_K, hidden, inter, moe_dim)
        glm53_moe_prefill_body[
            num_cores, TOP_K, limit, scaling, swiglu_clamp=swiglu_clamp
        ](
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
        dense_ffn_body[num_cores, limit, swiglu_clamp=swiglu_clamp](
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
    comptime if mhc:
        mhc_write_back_body[DType.float16, num_cores](
            mid_streams,
            ffn_out,
            ffn_post,
            ffn_comb,
            out_streams,
            tokens,
            hidden,
        )
    else:
        _plain_residual_barrier[num_cores](n_ranks)
        residual_add_stage[num_cores](
            out_streams, mid_streams, ffn_out, tokens * hidden
        )


@inline(.never)
def glm53_dsa_layer_kernel[
    num_cores: Int,
    num_heads: Int,
    qk: Int,
    v: Int,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    attn_scale: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
    qs_head_scale: Float32,
    qs_dim_scale: Float32,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_qa: U8Ptr,
    w_kva: U8Ptr,
    qa_gamma: F16Ptr,
    kva_gamma: F16Ptr,
    w_wk: F16Ptr,
    w_gate: F16Ptr,
    w_wp: F16Ptr,
    kn_gamma: F16Ptr,
    kn_beta: F16Ptr,
    ape16: F16Ptr,
    w_wqb: F16Ptr,
    w_qb: U8Ptr,
    kv_b: F16Ptr,
    w_o: U8Ptr,
    latent_cache: F16Ptr,
    cache_lengths: U32Ptr,
    latent_lut: U32Ptr,
    row_offsets: U32Ptr,
    tail_ring: F16Ptr,
    slot_idx: U32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    index_lut: U32Ptr,
    index_cache_lengths: U32Ptr,
    pool_row_offsets: U32Ptr,
    first_pool: I32Ptr,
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
    q_lora: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    latent_max_pages: Int,
    latent_layers: Int,
    index_max_pages: Int,
    index_layers: Int,
    layer_idx: Int,
    unit: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    mnp: Int,
    prefill_unit: Int,
    scorer_n: Int,
    nch: Int,
    q_tiles: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The decode launch's entry: one token, see `_dsa_layer_decode`. It is
    separate from `glm53_dsa_layer_prefill_kernel` so a decode launch loads
    none of the prefill code: the device's per-launch preparation grows with
    the loaded image. GLM-5.3-Flash's layer: `dsa_layer_kernel` with mHC, no
    rope in the layer and the k-pooled indexer, kept as its own entry. `fix`
    rebases the pointers a packed launch maps by a shared descriptor
    (`layer_ptr`)."""
    var raw = StaticTuple[Int, 45](
        Int(streams),
        Int(out_streams),
        Int(arena),
        Int(a_fn),
        Int(a_base),
        Int(a_scale),
        Int(a_gamma),
        Int(w_qa),
        Int(w_kva),
        Int(qa_gamma),
        Int(kva_gamma),
        Int(w_wk),
        Int(w_gate),
        Int(w_wp),
        Int(kn_gamma),
        Int(kn_beta),
        Int(ape16),
        Int(w_wqb),
        Int(w_qb),
        Int(kv_b),
        Int(w_o),
        Int(latent_cache),
        Int(cache_lengths),
        Int(latent_lut),
        Int(row_offsets),
        Int(tail_ring),
        Int(slot_idx),
        Int(k_blocks),
        Int(k_scales),
        Int(index_lut),
        Int(index_cache_lengths),
        Int(pool_row_offsets),
        Int(first_pool),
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
    _dsa_layer_decode[
        num_cores,
        num_heads,
        qk,
        v,
        TOP_K,
        limit,
        scaling,
        attn_scale,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        epsilon,
        qs_head_scale,
        qs_dim_scale,
        True,
        0,
        0,
        False,
        True,
    ](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Float16](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[Float32](raw, fix, 4),
        layer_ptr[Float32](raw, fix, 5),
        layer_ptr[Float16](raw, fix, 6),
        layer_ptr[UInt8](raw, fix, 7),
        layer_ptr[UInt8](raw, fix, 8),
        layer_ptr[Float16](raw, fix, 9),
        layer_ptr[Float16](raw, fix, 10),
        layer_ptr[Float16](raw, fix, 11),
        layer_ptr[Float16](raw, fix, 12),
        layer_ptr[Float16](raw, fix, 13),
        layer_ptr[Float16](raw, fix, 14),
        layer_ptr[Float16](raw, fix, 15),
        layer_ptr[Float16](raw, fix, 16),
        layer_ptr[Float16](raw, fix, 17),
        layer_ptr[UInt8](raw, fix, 18),
        layer_ptr[Float16](raw, fix, 19),
        layer_ptr[UInt8](raw, fix, 20),
        layer_ptr[Float16](raw, fix, 21),
        layer_ptr[UInt32](raw, fix, 22),
        layer_ptr[UInt32](raw, fix, 23),
        layer_ptr[UInt32](raw, fix, 24),
        layer_ptr[Float16](raw, fix, 25),
        layer_ptr[UInt32](raw, fix, 26),
        layer_ptr[Int8](raw, fix, 27),
        layer_ptr[Float16](raw, fix, 28),
        layer_ptr[UInt32](raw, fix, 29),
        layer_ptr[UInt32](raw, fix, 30),
        layer_ptr[UInt32](raw, fix, 31),
        layer_ptr[Int32](raw, fix, 32),
        layer_ptr[Float16](raw, fix, 33),
        layer_ptr[Float32](raw, fix, 34),
        layer_ptr[Float32](raw, fix, 35),
        layer_ptr[Float16](raw, fix, 36),
        layer_ptr[Float16](raw, fix, 37),
        layer_ptr[Float32](raw, fix, 38),
        layer_ptr[UInt8](raw, fix, 39),
        layer_ptr[UInt8](raw, fix, 40),
        layer_ptr[UInt8](raw, fix, 41),
        layer_ptr[UInt8](raw, fix, 42),
        layer_ptr[UInt8](raw, fix, 43),
        layer_ptr[UInt8](raw, fix, 44),
        I32Ptr.unsafe_dangling(),
        F16Ptr.unsafe_dangling(),
        hidden,
        q_lora,
        E,
        inter,
        moe_dim,
        rows_per_pass,
        n_ranks,
        latent_max_pages,
        latent_layers,
        index_max_pages,
        index_layers,
        layer_idx,
        unit,
        tokens,
        batch,
        rows_cap,
        b_scratch_bytes,
        mnp,
        prefill_unit,
        scorer_n,
        nch,
        q_tiles,
        data,
        tcm,
        signals,
    )


@inline(.never)
def glm53_dsa_layer_rows_kernel[
    num_cores: Int,
    num_heads: Int,
    qk: Int,
    v: Int,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    attn_scale: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
    qs_head_scale: Float32,
    qs_dim_scale: Float32,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_qa: U8Ptr,
    w_kva: U8Ptr,
    qa_gamma: F16Ptr,
    kva_gamma: F16Ptr,
    w_wk: F16Ptr,
    w_gate: F16Ptr,
    w_wp: F16Ptr,
    kn_gamma: F16Ptr,
    kn_beta: F16Ptr,
    ape16: F16Ptr,
    w_wqb: F16Ptr,
    w_qb: U8Ptr,
    kv_b: F16Ptr,
    w_o: U8Ptr,
    latent_cache: F16Ptr,
    cache_lengths: U32Ptr,
    latent_lut: U32Ptr,
    row_offsets: U32Ptr,
    tail_ring: F16Ptr,
    slot_idx: U32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    index_lut: U32Ptr,
    index_cache_lengths: U32Ptr,
    pool_row_offsets: U32Ptr,
    first_pool: I32Ptr,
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
    q_lora: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    latent_max_pages: Int,
    latent_layers: Int,
    index_max_pages: Int,
    index_layers: Int,
    layer_idx: Int,
    unit: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    mnp: Int,
    prefill_unit: Int,
    scorer_n: Int,
    nch: Int,
    q_tiles: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The GLM-5.3-Flash decode launch's entry for `tokens` sequences of one
    token each, see `_flash_dsa_layer_decode_rows`; `glm53_dsa_layer_kernel`'s
    arguments. It is separate from that entry so a one-token launch's image
    stays as it is."""
    var raw = StaticTuple[Int, 45](
        Int(streams),
        Int(out_streams),
        Int(arena),
        Int(a_fn),
        Int(a_base),
        Int(a_scale),
        Int(a_gamma),
        Int(w_qa),
        Int(w_kva),
        Int(qa_gamma),
        Int(kva_gamma),
        Int(w_wk),
        Int(w_gate),
        Int(w_wp),
        Int(kn_gamma),
        Int(kn_beta),
        Int(ape16),
        Int(w_wqb),
        Int(w_qb),
        Int(kv_b),
        Int(w_o),
        Int(latent_cache),
        Int(cache_lengths),
        Int(latent_lut),
        Int(row_offsets),
        Int(tail_ring),
        Int(slot_idx),
        Int(k_blocks),
        Int(k_scales),
        Int(index_lut),
        Int(index_cache_lengths),
        Int(pool_row_offsets),
        Int(first_pool),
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
    _flash_dsa_layer_decode_rows[
        num_cores,
        num_heads,
        qk,
        v,
        TOP_K,
        limit,
        scaling,
        attn_scale,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        epsilon,
        qs_head_scale,
        qs_dim_scale,
    ](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Float16](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[Float32](raw, fix, 4),
        layer_ptr[Float32](raw, fix, 5),
        layer_ptr[Float16](raw, fix, 6),
        layer_ptr[UInt8](raw, fix, 7),
        layer_ptr[UInt8](raw, fix, 8),
        layer_ptr[Float16](raw, fix, 9),
        layer_ptr[Float16](raw, fix, 10),
        layer_ptr[Float16](raw, fix, 11),
        layer_ptr[Float16](raw, fix, 12),
        layer_ptr[Float16](raw, fix, 13),
        layer_ptr[Float16](raw, fix, 14),
        layer_ptr[Float16](raw, fix, 15),
        layer_ptr[Float16](raw, fix, 16),
        layer_ptr[Float16](raw, fix, 17),
        layer_ptr[UInt8](raw, fix, 18),
        layer_ptr[Float16](raw, fix, 19),
        layer_ptr[UInt8](raw, fix, 20),
        layer_ptr[Float16](raw, fix, 21),
        layer_ptr[UInt32](raw, fix, 22),
        layer_ptr[UInt32](raw, fix, 23),
        layer_ptr[UInt32](raw, fix, 24),
        layer_ptr[Float16](raw, fix, 25),
        layer_ptr[UInt32](raw, fix, 26),
        layer_ptr[Int8](raw, fix, 27),
        layer_ptr[Float16](raw, fix, 28),
        layer_ptr[UInt32](raw, fix, 29),
        layer_ptr[Float16](raw, fix, 33),
        layer_ptr[Float32](raw, fix, 34),
        layer_ptr[Float32](raw, fix, 35),
        layer_ptr[Float16](raw, fix, 36),
        layer_ptr[Float16](raw, fix, 37),
        layer_ptr[Float32](raw, fix, 38),
        layer_ptr[UInt8](raw, fix, 39),
        layer_ptr[UInt8](raw, fix, 40),
        layer_ptr[UInt8](raw, fix, 41),
        layer_ptr[UInt8](raw, fix, 42),
        layer_ptr[UInt8](raw, fix, 43),
        layer_ptr[UInt8](raw, fix, 44),
        hidden,
        q_lora,
        E,
        inter,
        moe_dim,
        rows_per_pass,
        n_ranks,
        latent_max_pages,
        latent_layers,
        index_max_pages,
        index_layers,
        layer_idx,
        unit,
        tokens,
        data,
        tcm,
        signals,
    )


@inline(.never)
def dsa_layer_kernel[
    num_cores: Int,
    num_heads: Int,
    qk: Int,
    v: Int,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    attn_scale: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
    qs_head_scale: Float32,
    qs_dim_scale: Float32,
    mhc: Bool,
    rope_dim: Int,
    selection_width: Int,
    token_indexer: Bool,
    moe: Bool,
    swiglu_clamp: Bool = True,
    entry_round: Bool = False,
    multi_row: Bool = False,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_qa: U8Ptr,
    w_kva: U8Ptr,
    qa_gamma: F16Ptr,
    kva_gamma: F16Ptr,
    w_wk: F16Ptr,
    w_gate: F16Ptr,
    w_wp: F16Ptr,
    kn_gamma: F16Ptr,
    kn_beta: F16Ptr,
    ape16: F16Ptr,
    w_wqb: F16Ptr,
    w_qb: U8Ptr,
    kv_b: F16Ptr,
    w_o: U8Ptr,
    latent_cache: F16Ptr,
    cache_lengths: U32Ptr,
    latent_lut: U32Ptr,
    row_offsets: U32Ptr,
    tail_ring: F16Ptr,
    slot_idx: U32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    index_lut: U32Ptr,
    index_cache_lengths: U32Ptr,
    pool_row_offsets: U32Ptr,
    first_pool: I32Ptr,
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
    selection: I32Ptr,
    freqs: F16Ptr,
    hidden: Int,
    q_lora: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    latent_max_pages: Int,
    latent_layers: Int,
    index_max_pages: Int,
    index_layers: Int,
    layer_idx: Int,
    unit: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    mnp: Int,
    prefill_unit: Int,
    scorer_n: Int,
    nch: Int,
    q_tiles: Int,
    score_rows: Int,
    latent_blocks: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The decode launch's entry of a DSA layer with the given switches.
    `fix` rebases the pointers a packed launch maps by a shared descriptor
    (`layer_ptr`), the selection and `freqs` included.

    Parameters:
        num_cores: NSPs the launch spans.
        num_heads: MLA query heads on this device.
        qk: Query head width, the rope part included.
        v: Value head width.
        TOP_K: Experts each token routes to.
        limit: The experts' SwiGLU clamp.
        scaling: The routed experts' scaling factor.
        attn_scale: The attention softmax scale.
        sinkhorn_iters: Sinkhorn iterations of the mHC mapping.
        hc_eps: Epsilon of the mHC mapping.
        rms_norm_eps: Epsilon of the two input norms.
        epsilon: Epsilon of the `q_a` and latent norms.
        qs_head_scale: The indexer's head-weight scale (`index_n_heads^-0.5`).
        qs_dim_scale: The indexer's head-dimension scale
            (`index_head_dim^-0.5`).
        mhc: The layer's residual is mHC's `HC_MULT` streams (`a_fn`,
            `a_base`, `a_scale`, `f_fn`, `f_base`, `f_scale` read); else one
            stream, `h = x + attn(rms_norm(x))`, `out = h +
            ffn(rms_norm(h))`, with `a_gamma` and `f_gamma` the two norms'.
        rope_dim: 0, or the width of the rope part MLA's query heads (the
            last `rope_dim` of `qk`) and latent rows (after the 512-wide
            latent) carry: rotated in the layer by interleaved RoPE at the
            token's position, from `freqs` (`[positions, rope_dim]` fp16,
            `rope_dim / 2` cos/sin pairs a row), before the latent store and
            the attention. `kv_b` then holds `qk - rope_dim` key rows a head.
        selection_width: 0 runs GLM-5.3-Flash's k-pooled indexer. Above 0
            the layer runs no indexer stage and reads its selection from
            `selection` (`[T, selection_width]` int32 physical rows of the
            latent cache, `block_id * 128 + offset`, -1 past the last; a row
            that sees at most `selection_width` positions lists all of them
            in order). The attention reads no page table, so
            `latent_max_pages` has no cap.
        token_indexer: With `selection_width` 2048, a "full" layer: it runs
            the token-level indexer (`kpool` 1: `w_wk` and its LayerNorm
            `kn_gamma`, `kn_beta`; `w_wp`; `w_wqb`; RoPE from `freqs` on the
            leading 64 channels of the index key and query heads), stores its
            keys into the index-K cache (`k_blocks`, `k_scales`, `index_lut`,
            at `cache_lengths`) and writes `selection` before reading it, so
            the next "shared" layers can take the same buffer (physical rows
            name no layer). False reads `selection` as given (a "shared"
            layer). A key on an unmapped page (`latent_lut` entry at or
            above `latent_blocks`) is -1. A context above
            `GLM53_INDEX_TOKEN_MAX_KEYS` (1048576) tokens is unsupported: the
            launcher raises.
        moe: The feed-forward is the MoE (`router_w`, `router_bias`, the
            shared expert `w_sg`, `w_su`, `w_sd` and the routed experts
            `w_eg`, `w_eu`, `w_ed`); else the dense SwiGLU MLP of a
            `first_k_dense_replace` layer, its MXFP8 gate, up and down grids in
            `w_sg`, `w_su`, `w_sd` (`inter` its width on this device), the
            KDA layer's dense variant's stages.
        swiglu_clamp: The SwiGLU of the MoE or dense feed-forward clamps at
            `limit` (GLM-5.3-Flash); False clamps nothing, as B200 computes
            the GLM 744B models' SwiGLU (`limit` is then unused).
        entry_round: The attention site's all-reduce, the launch's first,
            takes `qshmem_allreduce_put_body`'s entry round: a pipeline
            stage's launch, which can follow a device-to-device copy.
        multi_row: The step is `tokens` (= `batch`) sequences of one token
            each, up to `DSA_DECODE_ROWS_LIMIT`, decoded as rows of the same
            stages: the projections read each weight once per group of up to
            `GEMV_GROUP_ROWS` rows, the attention takes every row at the
            one-token launch's cores per unit, the token indexer and the MoE
            go one row at a time, and the all-reduces take `[tokens,
            hidden]`. Every row is bit-identical to
            its sequence decoded alone. One residual stream and a selection
            only (`mhc` False, `selection_width` above 0).
    """
    # `fix` rebases pointers a packed launch maps by a shared descriptor.
    var raw = StaticTuple[Int, 47](
        Int(streams),
        Int(out_streams),
        Int(arena),
        Int(a_fn),
        Int(a_base),
        Int(a_scale),
        Int(a_gamma),
        Int(w_qa),
        Int(w_kva),
        Int(qa_gamma),
        Int(kva_gamma),
        Int(w_wk),
        Int(w_gate),
        Int(w_wp),
        Int(kn_gamma),
        Int(kn_beta),
        Int(ape16),
        Int(w_wqb),
        Int(w_qb),
        Int(kv_b),
        Int(w_o),
        Int(latent_cache),
        Int(cache_lengths),
        Int(latent_lut),
        Int(row_offsets),
        Int(tail_ring),
        Int(slot_idx),
        Int(k_blocks),
        Int(k_scales),
        Int(index_lut),
        Int(index_cache_lengths),
        Int(pool_row_offsets),
        Int(first_pool),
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
        Int(selection),
        Int(freqs),
    )
    _dsa_layer_decode[
        num_cores,
        num_heads,
        qk,
        v,
        TOP_K,
        limit,
        scaling,
        attn_scale,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        epsilon,
        qs_head_scale,
        qs_dim_scale,
        mhc,
        rope_dim,
        selection_width,
        token_indexer,
        moe,
        swiglu_clamp,
        entry_round,
        multi_row,
    ](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Float16](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[Float32](raw, fix, 4),
        layer_ptr[Float32](raw, fix, 5),
        layer_ptr[Float16](raw, fix, 6),
        layer_ptr[UInt8](raw, fix, 7),
        layer_ptr[UInt8](raw, fix, 8),
        layer_ptr[Float16](raw, fix, 9),
        layer_ptr[Float16](raw, fix, 10),
        layer_ptr[Float16](raw, fix, 11),
        layer_ptr[Float16](raw, fix, 12),
        layer_ptr[Float16](raw, fix, 13),
        layer_ptr[Float16](raw, fix, 14),
        layer_ptr[Float16](raw, fix, 15),
        layer_ptr[Float16](raw, fix, 16),
        layer_ptr[Float16](raw, fix, 17),
        layer_ptr[UInt8](raw, fix, 18),
        layer_ptr[Float16](raw, fix, 19),
        layer_ptr[UInt8](raw, fix, 20),
        layer_ptr[Float16](raw, fix, 21),
        layer_ptr[UInt32](raw, fix, 22),
        layer_ptr[UInt32](raw, fix, 23),
        layer_ptr[UInt32](raw, fix, 24),
        layer_ptr[Float16](raw, fix, 25),
        layer_ptr[UInt32](raw, fix, 26),
        layer_ptr[Int8](raw, fix, 27),
        layer_ptr[Float16](raw, fix, 28),
        layer_ptr[UInt32](raw, fix, 29),
        layer_ptr[UInt32](raw, fix, 30),
        layer_ptr[UInt32](raw, fix, 31),
        layer_ptr[Int32](raw, fix, 32),
        layer_ptr[Float16](raw, fix, 33),
        layer_ptr[Float32](raw, fix, 34),
        layer_ptr[Float32](raw, fix, 35),
        layer_ptr[Float16](raw, fix, 36),
        layer_ptr[Float16](raw, fix, 37),
        layer_ptr[Float32](raw, fix, 38),
        layer_ptr[UInt8](raw, fix, 39),
        layer_ptr[UInt8](raw, fix, 40),
        layer_ptr[UInt8](raw, fix, 41),
        layer_ptr[UInt8](raw, fix, 42),
        layer_ptr[UInt8](raw, fix, 43),
        layer_ptr[UInt8](raw, fix, 44),
        layer_ptr[Int32](raw, fix, 45),
        layer_ptr[Float16](raw, fix, 46),
        hidden,
        q_lora,
        E,
        inter,
        moe_dim,
        rows_per_pass,
        n_ranks,
        latent_max_pages,
        latent_layers,
        index_max_pages,
        index_layers,
        layer_idx,
        unit,
        tokens,
        batch,
        rows_cap,
        b_scratch_bytes,
        mnp,
        prefill_unit,
        scorer_n,
        nch,
        q_tiles,
        data,
        tcm,
        signals,
        latent_blocks=latent_blocks,
    )


@always_inline
def _dsa_layer_decode[
    num_cores: Int,
    num_heads: Int,
    qk: Int,
    v: Int,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    attn_scale: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
    qs_head_scale: Float32,
    qs_dim_scale: Float32,
    mhc: Bool,
    rope_dim: Int,
    selection_width: Int,
    token_indexer: Bool,
    moe: Bool,
    swiglu_clamp: Bool = True,
    entry_round: Bool = False,
    multi_row: Bool = False,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_qa: U8Ptr,
    w_kva: U8Ptr,
    qa_gamma: F16Ptr,
    kva_gamma: F16Ptr,
    w_wk: F16Ptr,
    w_gate: F16Ptr,
    w_wp: F16Ptr,
    kn_gamma: F16Ptr,
    kn_beta: F16Ptr,
    ape16: F16Ptr,
    w_wqb: F16Ptr,
    w_qb: U8Ptr,
    kv_b: F16Ptr,
    w_o: U8Ptr,
    latent_cache: F16Ptr,
    cache_lengths: U32Ptr,
    latent_lut: U32Ptr,
    row_offsets: U32Ptr,
    tail_ring: F16Ptr,
    slot_idx: U32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    index_lut: U32Ptr,
    index_cache_lengths: U32Ptr,
    pool_row_offsets: U32Ptr,
    first_pool: I32Ptr,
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
    selection: I32Ptr,
    freqs: F16Ptr,
    hidden: Int,
    q_lora: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    latent_max_pages: Int,
    latent_layers: Int,
    index_max_pages: Int,
    index_layers: Int,
    layer_idx: Int,
    unit: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    mnp: Int,
    prefill_unit: Int,
    scorer_n: Int,
    nch: Int,
    q_tiles: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
    latent_blocks: Int = 0,
):
    """The decode layer of `dsa_layer_kernel`'s switches: one token, or
    with `multi_row` `tokens` rows of one token a sequence."""
    comptime heads = num_heads
    comptime pooled = selection_width == 0
    comptime nope = qk - rope_dim
    comptime assert not multi_row or (
        not mhc and not pooled
    ), "dsa_layer: decode rows need one residual stream and a selection"
    var rows = 1
    comptime if multi_row:
        rows = tokens
    var s = DsaLayerScratch[mhc, rope_dim, pooled, token_indexer, moe](
        hidden, q_lora, heads, qk, v, E, TOP_K, inter, moe_dim, rows
    )
    var attn_post = region[Float32](arena, s.attn_post)
    var attn_comb = region[Float32](arena, s.attn_comb)
    var attn_mix = region[Float32](arena, s.attn_mix)
    var attn_normed = region[Float16](arena, s.attn_normed)
    var qa = region[Float16](arena, s.qa)
    var qr = region[Float16](arena, s.qr)
    var latent = region[Float16](arena, s.latent)
    var k_raw = region[Float16](arena, s.k_raw)
    var k = region[Float16](arena, s.k)
    var gate = region[Float16](arena, s.gate)
    var head_logits = region[Float32](arena, s.head_logits)
    var ape32 = region[Float32](arena, s.ape)
    var index_q = region[Float16](arena, s.index_q)
    var q = region[Float16](arena, s.q)
    var q_latent = region[Float16](arena, s.q_latent)
    var o_latent = region[Float16](arena, s.o_latent)
    var attn_vec = region[Float16](arena, s.attn_vec)
    var attn_out = region[Float16](arena, s.attn_out)
    var mid_streams = region[Float16](arena, s.mid_streams)
    var ffn_post = region[Float32](arena, s.ffn_post)
    var ffn_comb = region[Float32](arena, s.ffn_comb)
    var ffn_mix = region[Float32](arena, s.ffn_mix)
    var ffn_normed = region[Float16](arena, s.ffn_normed)
    var ffn_out = region[Float16](arena, s.ffn_out)
    var payload = rows * hidden * 2
    glm53_stamp_open(arena.unsafe_offset(s.total))
    prefetch_code_first()

    # Attention site. Its `post` and `comb` are computed beside the
    # all-reduce after the attention, off core 0's path.
    comptime if mhc:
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
    else:
        rms_norm_stage[num_cores, False, rms_norm_eps](
            streams, attn_normed, a_gamma, rows, hidden
        )
    glm53_stamp(ST_MHC_MAP_A)
    global_barrier[num_cores]()
    glm53_stamp(ST_BAR_MHC_A)
    prefetch_code_rest()
    _gemv_mxfp8_rows[num_cores, multi_row](
        qa, attn_normed, w_qa, hidden, q_lora, rows
    )
    glm53_stamp(ST_DSA_GEMV_QA)
    core_barrier()
    _gemv_mxfp8_rows[num_cores, multi_row](
        latent, attn_normed, w_kva, hidden, _LAT + rope_dim, rows
    )
    glm53_stamp(ST_DSA_GEMV_LATENT)
    comptime if pooled:
        core_barrier()
        gemv_kernel[num_cores](k_raw, attn_normed, w_wk, hidden, _ID)
        glm53_stamp(ST_DSA_GEMV_K)
        core_barrier()
        gemv_kernel[num_cores](gate, attn_normed, w_gate, hidden, _ID)
        glm53_stamp(ST_DSA_GEMV_GATE)
        core_barrier()
        _head_logits_stage[num_cores](
            head_logits, attn_normed, w_wp, hidden, _IH
        )
        glm53_stamp(ST_DSA_HEAD_LOGITS)
    elif token_indexer:
        core_barrier()
        _gemv_rows[num_cores, multi_row](
            k_raw, attn_normed, w_wk, hidden, _ID, rows
        )
        glm53_stamp(ST_DSA_GEMV_K)
        core_barrier()
        for r in range(rows):
            _head_logits_stage[num_cores](
                head_logits.unsafe_offset(r * _IH),
                attn_normed.unsafe_offset(r * hidden),
                w_wp,
                hidden,
                _IH,
            )
        glm53_stamp(ST_DSA_HEAD_LOGITS)
    global_barrier[num_cores]()
    glm53_stamp(ST_DSA_BAR_PROJ)
    rms_norm_stage[num_cores, False, epsilon](qa, qr, qa_gamma, rows, q_lora)
    glm53_stamp(ST_DSA_NORM_QA)
    comptime if pooled:
        core_barrier()
        _indexer_small_stage[num_cores](
            k, ape32, k_raw, kn_gamma, kn_beta, ape16
        )
        glm53_stamp(ST_DSA_INDEXER_SMALL)
    elif token_indexer:
        core_barrier()
        index_k_norm_body[num_cores](k, k_raw, kn_gamma, kn_beta, rows)
        glm53_stamp(ST_DSA_INDEXER_SMALL)
    global_barrier[num_cores]()
    glm53_stamp(ST_DSA_BAR_INDEXER)
    comptime if pooled or token_indexer:
        _gemv_rows[num_cores, multi_row](
            index_q, qr, w_wqb, q_lora, _IH * _ID, rows
        )
        glm53_stamp(ST_DSA_GEMV_INDEX_Q)
        core_barrier()
    _gemv_mxfp8_rows[num_cores, multi_row](
        q, qr, w_qb, q_lora, heads * qk, rows
    )
    glm53_stamp(ST_DSA_GEMV_Q)
    global_barrier[num_cores]()
    glm53_stamp(ST_DSA_BAR_Q)
    comptime if rope_dim == 0:
        absorb_q_body[num_cores](q, kv_b, q_latent, heads, qk, v, _LAT)
    else:
        # A row at a time: every unit is one head's columns of one row.
        for r in range(rows):
            absorb_q_body[num_cores, rope_dim](
                q.unsafe_offset(r * heads * qk),
                kv_b,
                q_latent.unsafe_offset(r * heads * (_LAT + rope_dim)),
                heads,
                nope,
                v,
                _LAT,
            )
        core_barrier()
        mla_rope_q_body[num_cores, rope_dim](
            q,
            q_latent,
            freqs,
            row_offsets,
            cache_lengths,
            rows,
            heads,
            qk,
            _LAT,
        )
    comptime if not pooled:
        # Without the indexer's store phase the latent store is its own
        # stage, here: it reads only the projection, as the absorb does.
        core_barrier()
        _latent_store_stage[num_cores, rope_dim](
            latent,
            kva_gamma,
            latent_cache,
            row_offsets,
            cache_lengths,
            latent_lut,
            latent_max_pages,
            latent_layers,
            layer_idx,
            rows,
            rows,
            epsilon,
            freqs,
        )
    glm53_stamp(ST_DSA_ABSORB_Q)
    global_barrier[num_cores]()
    glm53_stamp(ST_DSA_BAR_ABSORB_Q)
    comptime if token_indexer and multi_row:
        # The token-level indexer's phases of the decode core (`kpool` 1)
        # one row at a time, each a one-sequence step over every core: its
        # chunks and its cross-core select are then the one-row launch's.
        for r in range(rows):
            dsa_decode_core_body[num_cores, num_heads, 0, _LAYER_ATTN_RING, 1](
                DsaDecodeArgs(
                    Int(latent),
                    Int(kva_gamma),
                    Int(latent_cache),
                    Int(latent_lut) + r * latent_max_pages * 4,
                    latent_max_pages,
                    latent_layers,
                    Int(q_latent),
                    Int(o_latent),
                    Int(index_q) + r * _IH * _ID * 2,
                    Int(head_logits) + r * _IH * 4,
                    Int(k) + r * _ID * 2,
                    Int(k) + r * _ID * 2,
                    Int(freqs),
                    latent_blocks,
                    0,
                    Int(k_blocks),
                    Int(k_scales),
                    Int(index_lut) + r * index_max_pages * 4,
                    index_max_pages,
                    index_layers,
                    Int(row_offsets),
                    Int(cache_lengths) + r * 4,
                    Int(region[Int32](arena, s.merge)),
                    Int(selection) + r * GLM53_INDEX_TOPK * 4,
                    layer_idx,
                    1,
                    qs_head_scale,
                    qs_dim_scale,
                    epsilon,
                ),
                attn_scale.cast[DType.float16](),
            )
        global_barrier[num_cores]()
    elif token_indexer:
        # The token-level indexer's phases of the decode core (`kpool` 1):
        # the index key and query RoPE, the key store, the score and the
        # top-2048 select into `selection`, which the attention reads.
        dsa_decode_core_body[num_cores, num_heads, 0, _LAYER_ATTN_RING, 1](
            DsaDecodeArgs(
                Int(latent),
                Int(kva_gamma),
                Int(latent_cache),
                Int(latent_lut),
                latent_max_pages,
                latent_layers,
                Int(q_latent),
                Int(o_latent),
                Int(index_q),
                Int(head_logits),
                Int(k),
                Int(k),
                Int(freqs),
                latent_blocks,
                0,
                Int(k_blocks),
                Int(k_scales),
                Int(index_lut),
                index_max_pages,
                index_layers,
                Int(row_offsets),
                Int(cache_lengths),
                Int(region[Int32](arena, s.merge)),
                Int(selection),
                layer_idx,
                1,
                qs_head_scale,
                qs_dim_scale,
                epsilon,
            ),
            attn_scale.cast[DType.float16](),
        )
        global_barrier[num_cores]()
    comptime if not pooled:
        _sparse_rope_stage[
            num_cores,
            num_heads,
            _LAYER_ATTN_RING,
            1,
            rope_dim,
            selection_width,
            _max_unit_cores_for(num_cores, selection_width),
        ](
            q_latent,
            latent_cache,
            o_latent,
            row_offsets,
            cache_lengths,
            latent_lut,
            latent_max_pages,
            latent_layers,
            layer_idx,
            rows,
            attn_scale.cast[DType.float16](),
            selection,
            unit,
        )
    else:
        _dsa_core_stage[num_cores, num_heads](
            DsaDecodeArgs(
                Int(latent),
                Int(kva_gamma),
                Int(latent_cache),
                Int(latent_lut),
                latent_max_pages,
                latent_layers,
                Int(q_latent),
                Int(o_latent),
                Int(index_q),
                Int(head_logits),
                Int(k),
                Int(gate),
                Int(ape32),
                Int(tail_ring),
                Int(slot_idx),
                Int(k_blocks),
                Int(k_scales),
                Int(index_lut),
                index_max_pages,
                index_layers,
                Int(row_offsets),
                Int(cache_lengths),
                Int(region[Int32](arena, s.merge)),
                Int(region[Int32](arena, s.selection)),
                layer_idx,
                1,
                qs_head_scale,
                qs_dim_scale,
                epsilon,
            ),
            attn_scale.cast[DType.float16](),
            unit,
        )
    glm53_stamp(ST_DSA_CORE)
    global_barrier[num_cores]()
    glm53_stamp(ST_DSA_BAR_CORE)
    for r in range(rows):
        absorb_o_body[num_cores](
            o_latent.unsafe_offset(r * heads * _LAT),
            kv_b,
            attn_vec.unsafe_offset(r * heads * v),
            heads,
            nope,
            v,
            _LAT,
        )
    glm53_stamp(ST_DSA_ABSORB_O)
    global_barrier[num_cores]()
    glm53_stamp(ST_DSA_BAR_ABSORB_O)
    _gemv_mxfp8_rows[num_cores, multi_row](
        attn_out, attn_vec, w_o, heads * v, hidden, rows
    )
    glm53_stamp(ST_DSA_GEMV_O)
    comptime if mhc:
        allreduce_begin[num_cores, ST_AR_A, entry_round](
            attn_out, payload, n_ranks, data, tcm, signals
        )
        mhc_post_comb_decode_body[num_cores, sinkhorn_iters, hc_eps](
            attn_mix, a_base, a_scale, attn_post, attn_comb
        )
        allreduce_end[num_cores, ST_AR_A](n_ranks)

        # Feed-forward site, from the attention site's write-back, which core
        # 0 computes into its VTCM (and `mid_streams`) first.
        mhc_mapping_decode_body[
            num_cores,
            sinkhorn_iters,
            hc_eps,
            rms_norm_eps,
            defer_post_comb=True,
            write_back_first=True,
        ](
            streams,
            f_fn,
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
    else:
        allreduce_begin[num_cores, ST_AR_A, entry_round](
            attn_out, payload, n_ranks, data, tcm, signals
        )
        allreduce_end[num_cores, ST_AR_A](n_ranks)
        _plain_residual_barrier[num_cores](n_ranks)
        # Feed-forward site: `mid_streams` holds `h = x + attn`.
        residual_rms_norm_stage[num_cores, False, rms_norm_eps](
            ffn_normed, mid_streams, attn_out, streams, f_gamma, rows, hidden
        )
    glm53_stamp(ST_MHC_MAP_F)
    global_barrier[num_cores]()
    glm53_stamp(ST_BAR_MHC_F)
    comptime if moe and multi_row:
        # A row at a time, each the one-row launch's MoE: its routed experts
        # meet another row's only by chance, and the fold over several rows
        # costs more than a pass per row.
        for r in range(rows):
            if r > 0:
                # The previous row's combine still reads the routing tables.
                global_barrier[num_cores]()
            glm53_moe_decode_kernel[
                num_cores, TOP_K, limit, scaling, swiglu_clamp=swiglu_clamp
            ](
                ffn_out.unsafe_offset(r * hidden),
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
    elif moe:
        glm53_moe_decode_kernel[
            num_cores, TOP_K, limit, scaling, swiglu_clamp=swiglu_clamp
        ](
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
        # The dense MLP, as the KDA layer's dense variant runs it.
        var gate = region[Float16](arena, s.dense_gate)
        var up = region[Float16](arena, s.dense_up)
        var act = region[Float16](arena, s.dense_act)
        _gemv_mxfp8_rows[num_cores, multi_row](
            gate, ffn_normed, w_sg, hidden, inter, rows
        )
        glm53_stamp(ST_DENSE_GATE)
        core_barrier()
        glm53_stamp(ST_DENSE_BAR_GATE)
        _gemv_mxfp8_rows[num_cores, multi_row](
            up, ffn_normed, w_su, hidden, inter, rows
        )
        glm53_stamp(ST_DENSE_UP)
        global_barrier[num_cores]()
        glm53_stamp(ST_DENSE_BAR_UP)
        swiglu_stage[num_cores, limit, swiglu_clamp=swiglu_clamp](
            act, gate, up, rows * inter
        )
        glm53_stamp(ST_DENSE_SWIGLU)
        global_barrier[num_cores]()
        glm53_stamp(ST_DENSE_BAR_SWIGLU)
        _gemv_mxfp8_rows[num_cores, multi_row](
            ffn_out, act, w_sd, inter, hidden, rows
        )
        glm53_stamp(ST_DENSE_DOWN)
    comptime if mhc:
        allreduce_begin[num_cores, ST_AR_F](
            ffn_out, payload, n_ranks, data, tcm, signals
        )
        mhc_write_back_prep_body[num_cores, sinkhorn_iters, hc_eps](
            mid_streams, ffn_mix, f_base, f_scale, hidden
        )
        allreduce_end[num_cores, ST_AR_F](n_ranks)
        mhc_write_back_decode_body[num_cores](ffn_out, out_streams, hidden)
    else:
        allreduce_begin[num_cores, ST_AR_F](
            ffn_out, payload, n_ranks, data, tcm, signals
        )
        allreduce_end[num_cores, ST_AR_F](n_ranks)
        _plain_residual_barrier[num_cores](n_ranks)
        residual_add_stage[num_cores](
            out_streams, mid_streams, ffn_out, rows * hidden
        )
    glm53_stamp(ST_WB_F)
    glm53_stamp_close()


@always_inline
def _flash_dsa_layer_decode_rows[
    num_cores: Int,
    num_heads: Int,
    qk: Int,
    v: Int,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    attn_scale: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
    qs_head_scale: Float32,
    qs_dim_scale: Float32,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_qa: U8Ptr,
    w_kva: U8Ptr,
    qa_gamma: F16Ptr,
    kva_gamma: F16Ptr,
    w_wk: F16Ptr,
    w_gate: F16Ptr,
    w_wp: F16Ptr,
    kn_gamma: F16Ptr,
    kn_beta: F16Ptr,
    ape16: F16Ptr,
    w_wqb: F16Ptr,
    w_qb: U8Ptr,
    kv_b: F16Ptr,
    w_o: U8Ptr,
    latent_cache: F16Ptr,
    cache_lengths: U32Ptr,
    latent_lut: U32Ptr,
    row_offsets: U32Ptr,
    tail_ring: F16Ptr,
    slot_idx: U32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    index_lut: U32Ptr,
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
    q_lora: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    latent_max_pages: Int,
    latent_layers: Int,
    index_max_pages: Int,
    index_layers: Int,
    layer_idx: Int,
    unit: Int,
    rows: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The GLM-5.3-Flash decode step of `rows` sequences of one token each
    (mHC, no rope, the k-pooled indexer, MoE), every row computed as the
    one-token launch computes it alone: the mHC mapping and write-back over
    the rows (`mhc_mapping_body`, `mhc_write_back_body`, whose values the
    one-token decode bodies reproduce bit for bit), the projections through
    the batched GEMVs, the indexer's small stages and the absorb products a
    row at a time, the decode core over every row (each its own cache length,
    page rows and tail-ring slot) at the one-token launch's cores per unit,
    the MoE one row at a time and the all-reduces over `[rows, hidden]`."""
    comptime heads = num_heads
    var s = FlashDsaRowsScratch(
        rows, hidden, q_lora, heads, qk, v, E, TOP_K, inter, moe_dim
    )
    var attn_post = region[Float32](arena, s.attn_post)
    var attn_comb = region[Float32](arena, s.attn_comb)
    var attn_collapsed = region[Float16](arena, s.attn_collapsed)
    var attn_normed = region[Float16](arena, s.attn_normed)
    var qa = region[Float16](arena, s.qa)
    var qr = region[Float16](arena, s.qr)
    var latent = region[Float16](arena, s.latent)
    var k_raw = region[Float16](arena, s.k_raw)
    var k = region[Float16](arena, s.k)
    var gate = region[Float16](arena, s.gate)
    var head_logits = region[Float32](arena, s.head_logits)
    var ape32 = region[Float32](arena, s.ape)
    var index_q = region[Float16](arena, s.index_q)
    var q = region[Float16](arena, s.q)
    var q_latent = region[Float16](arena, s.q_latent)
    var o_latent = region[Float16](arena, s.o_latent)
    var attn_vec = region[Float16](arena, s.attn_vec)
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
    gemv_mxfp8_rows[num_cores](qa, attn_normed, w_qa, hidden, q_lora, rows)
    core_barrier()
    gemv_mxfp8_rows[num_cores](latent, attn_normed, w_kva, hidden, _LAT, rows)
    core_barrier()
    gemv_rows[num_cores](k_raw, attn_normed, w_wk, hidden, _ID, rows)
    core_barrier()
    gemv_rows[num_cores](gate, attn_normed, w_gate, hidden, _ID, rows)
    for r in range(rows):
        core_barrier()
        _head_logits_stage[num_cores](
            head_logits.unsafe_offset(r * _IH),
            attn_normed.unsafe_offset(r * hidden),
            w_wp,
            hidden,
            _IH,
        )
    global_barrier[num_cores]()
    rms_norm_stage[num_cores, False, epsilon](qa, qr, qa_gamma, rows, q_lora)
    for r in range(rows):
        core_barrier()
        _indexer_small_stage[num_cores](
            k.unsafe_offset(r * _ID),
            ape32,
            k_raw.unsafe_offset(r * _ID),
            kn_gamma,
            kn_beta,
            ape16,
        )
    global_barrier[num_cores]()
    gemv_rows[num_cores](index_q, qr, w_wqb, q_lora, _IH * _ID, rows)
    core_barrier()
    gemv_mxfp8_rows[num_cores](q, qr, w_qb, q_lora, heads * qk, rows)
    global_barrier[num_cores]()
    for r in range(rows):
        if r > 0:
            core_barrier()
        absorb_q_body[num_cores](
            q.unsafe_offset(r * heads * qk),
            kv_b,
            q_latent.unsafe_offset(r * heads * _LAT),
            heads,
            qk,
            v,
            _LAT,
        )
    global_barrier[num_cores]()
    _dsa_core_stage[num_cores, num_heads](
        DsaDecodeArgs(
            Int(latent),
            Int(kva_gamma),
            Int(latent_cache),
            Int(latent_lut),
            latent_max_pages,
            latent_layers,
            Int(q_latent),
            Int(o_latent),
            Int(index_q),
            Int(head_logits),
            Int(k),
            Int(gate),
            Int(ape32),
            Int(tail_ring),
            Int(slot_idx),
            Int(k_blocks),
            Int(k_scales),
            Int(index_lut),
            index_max_pages,
            index_layers,
            Int(row_offsets),
            Int(cache_lengths),
            Int(region[Int32](arena, s.merge)),
            Int(region[Int32](arena, s.selection)),
            layer_idx,
            rows,
            qs_head_scale,
            qs_dim_scale,
            epsilon,
        ),
        attn_scale.cast[DType.float16](),
        unit,
    )
    global_barrier[num_cores]()
    for r in range(rows):
        if r > 0:
            core_barrier()
        absorb_o_body[num_cores](
            o_latent.unsafe_offset(r * heads * _LAT),
            kv_b,
            attn_vec.unsafe_offset(r * heads * v),
            heads,
            qk,
            v,
            _LAT,
        )
    global_barrier[num_cores]()
    gemv_mxfp8_rows[num_cores](attn_out, attn_vec, w_o, heads * v, hidden, rows)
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
    var one = DsaLayerScratch(
        hidden, q_lora, heads, qk, v, E, TOP_K, inter, moe_dim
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
    allreduce_phase[num_cores](ffn_out, payload, n_ranks, data, tcm, signals)
    if n_ranks == 1:
        global_barrier[num_cores]()
    mhc_write_back_body[DType.float16, num_cores](
        mid_streams, ffn_out, ffn_post, ffn_comb, out_streams, rows, hidden
    )


@inline(.never)
def glm53_dsa_layer_prefill_kernel[
    num_cores: Int,
    num_heads: Int,
    qk: Int,
    v: Int,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    attn_scale: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
    qs_head_scale: Float32,
    qs_dim_scale: Float32,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_qa: U8Ptr,
    w_kva: U8Ptr,
    qa_gamma: F16Ptr,
    kva_gamma: F16Ptr,
    w_wk: F16Ptr,
    w_gate: F16Ptr,
    w_wp: F16Ptr,
    kn_gamma: F16Ptr,
    kn_beta: F16Ptr,
    ape16: F16Ptr,
    w_wqb: F16Ptr,
    w_qb: U8Ptr,
    kv_b: F16Ptr,
    w_o: U8Ptr,
    latent_cache: F16Ptr,
    cache_lengths: U32Ptr,
    latent_lut: U32Ptr,
    row_offsets: U32Ptr,
    tail_ring: F16Ptr,
    slot_idx: U32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    index_lut: U32Ptr,
    index_cache_lengths: U32Ptr,
    pool_row_offsets: U32Ptr,
    first_pool: I32Ptr,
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
    q_lora: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    latent_max_pages: Int,
    latent_layers: Int,
    index_max_pages: Int,
    index_layers: Int,
    layer_idx: Int,
    unit: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    mnp: Int,
    prefill_unit: Int,
    scorer_n: Int,
    nch: Int,
    q_tiles: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The launch entry for more than one token: the prefill bodies, see
    `_dsa_layer_prefill`. The host picks it over `glm53_dsa_layer_kernel` on
    the token count."""
    # `fix` rebases pointers a packed launch maps by a shared descriptor.
    var raw = StaticTuple[Int, 45](
        Int(streams),
        Int(out_streams),
        Int(arena),
        Int(a_fn),
        Int(a_base),
        Int(a_scale),
        Int(a_gamma),
        Int(w_qa),
        Int(w_kva),
        Int(qa_gamma),
        Int(kva_gamma),
        Int(w_wk),
        Int(w_gate),
        Int(w_wp),
        Int(kn_gamma),
        Int(kn_beta),
        Int(ape16),
        Int(w_wqb),
        Int(w_qb),
        Int(kv_b),
        Int(w_o),
        Int(latent_cache),
        Int(cache_lengths),
        Int(latent_lut),
        Int(row_offsets),
        Int(tail_ring),
        Int(slot_idx),
        Int(k_blocks),
        Int(k_scales),
        Int(index_lut),
        Int(index_cache_lengths),
        Int(pool_row_offsets),
        Int(first_pool),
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
    _dsa_layer_prefill[
        num_cores,
        num_heads,
        qk,
        v,
        TOP_K,
        limit,
        scaling,
        attn_scale,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        epsilon,
        qs_head_scale,
        qs_dim_scale,
        True,
        0,
        0,
        False,
        True,
    ](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Float16](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[Float32](raw, fix, 4),
        layer_ptr[Float32](raw, fix, 5),
        layer_ptr[Float16](raw, fix, 6),
        layer_ptr[UInt8](raw, fix, 7),
        layer_ptr[UInt8](raw, fix, 8),
        layer_ptr[Float16](raw, fix, 9),
        layer_ptr[Float16](raw, fix, 10),
        layer_ptr[Float16](raw, fix, 11),
        layer_ptr[Float16](raw, fix, 12),
        layer_ptr[Float16](raw, fix, 13),
        layer_ptr[Float16](raw, fix, 14),
        layer_ptr[Float16](raw, fix, 15),
        layer_ptr[Float16](raw, fix, 16),
        layer_ptr[Float16](raw, fix, 17),
        layer_ptr[UInt8](raw, fix, 18),
        layer_ptr[Float16](raw, fix, 19),
        layer_ptr[UInt8](raw, fix, 20),
        layer_ptr[Float16](raw, fix, 21),
        layer_ptr[UInt32](raw, fix, 22),
        layer_ptr[UInt32](raw, fix, 23),
        layer_ptr[UInt32](raw, fix, 24),
        layer_ptr[Float16](raw, fix, 25),
        layer_ptr[UInt32](raw, fix, 26),
        layer_ptr[Int8](raw, fix, 27),
        layer_ptr[Float16](raw, fix, 28),
        layer_ptr[UInt32](raw, fix, 29),
        layer_ptr[UInt32](raw, fix, 30),
        layer_ptr[UInt32](raw, fix, 31),
        layer_ptr[Int32](raw, fix, 32),
        layer_ptr[Float16](raw, fix, 33),
        layer_ptr[Float32](raw, fix, 34),
        layer_ptr[Float32](raw, fix, 35),
        layer_ptr[Float16](raw, fix, 36),
        layer_ptr[Float16](raw, fix, 37),
        layer_ptr[Float32](raw, fix, 38),
        layer_ptr[UInt8](raw, fix, 39),
        layer_ptr[UInt8](raw, fix, 40),
        layer_ptr[UInt8](raw, fix, 41),
        layer_ptr[UInt8](raw, fix, 42),
        layer_ptr[UInt8](raw, fix, 43),
        layer_ptr[UInt8](raw, fix, 44),
        I32Ptr.unsafe_dangling(),
        F16Ptr.unsafe_dangling(),
        hidden,
        q_lora,
        E,
        inter,
        moe_dim,
        rows_per_pass,
        n_ranks,
        latent_max_pages,
        latent_layers,
        index_max_pages,
        index_layers,
        layer_idx,
        unit,
        tokens,
        batch,
        rows_cap,
        b_scratch_bytes,
        mnp,
        prefill_unit,
        scorer_n,
        nch,
        q_tiles,
        0,
        data,
        tcm,
        signals,
    )


@inline(.never)
def dsa_layer_prefill_kernel[
    num_cores: Int,
    num_heads: Int,
    qk: Int,
    v: Int,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    attn_scale: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
    qs_head_scale: Float32,
    qs_dim_scale: Float32,
    mhc: Bool,
    rope_dim: Int,
    selection_width: Int,
    token_indexer: Bool,
    moe: Bool,
    swiglu_clamp: Bool = True,
](
    streams: F16Ptr,
    out_streams: F16Ptr,
    arena: U8Ptr,
    a_fn: F16Ptr,
    a_base: F32Ptr,
    a_scale: F32Ptr,
    a_gamma: F16Ptr,
    w_qa: U8Ptr,
    w_kva: U8Ptr,
    qa_gamma: F16Ptr,
    kva_gamma: F16Ptr,
    w_wk: F16Ptr,
    w_gate: F16Ptr,
    w_wp: F16Ptr,
    kn_gamma: F16Ptr,
    kn_beta: F16Ptr,
    ape16: F16Ptr,
    w_wqb: F16Ptr,
    w_qb: U8Ptr,
    kv_b: F16Ptr,
    w_o: U8Ptr,
    latent_cache: F16Ptr,
    cache_lengths: U32Ptr,
    latent_lut: U32Ptr,
    row_offsets: U32Ptr,
    tail_ring: F16Ptr,
    slot_idx: U32Ptr,
    k_blocks: Pointer[Int8, MutUnsafeAnyOrigin],
    k_scales: F16Ptr,
    index_lut: U32Ptr,
    index_cache_lengths: U32Ptr,
    pool_row_offsets: U32Ptr,
    first_pool: I32Ptr,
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
    selection: I32Ptr,
    freqs: F16Ptr,
    hidden: Int,
    q_lora: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    rows_per_pass: Int,
    n_ranks: Int,
    latent_max_pages: Int,
    latent_layers: Int,
    index_max_pages: Int,
    index_layers: Int,
    layer_idx: Int,
    unit: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    mnp: Int,
    prefill_unit: Int,
    scorer_n: Int,
    nch: Int,
    q_tiles: Int,
    score_rows: Int,
    latent_blocks: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """`dsa_layer_kernel`'s launch entry for more than one token. The
    token-level indexer (`token_indexer`) scores and selects `score_rows`
    query rows at a time (`_token_index_rows`); the dense MLP (`moe` false)
    is `dense_ffn_body`."""
    # `fix` rebases pointers a packed launch maps by a shared descriptor.
    var raw = StaticTuple[Int, 47](
        Int(streams),
        Int(out_streams),
        Int(arena),
        Int(a_fn),
        Int(a_base),
        Int(a_scale),
        Int(a_gamma),
        Int(w_qa),
        Int(w_kva),
        Int(qa_gamma),
        Int(kva_gamma),
        Int(w_wk),
        Int(w_gate),
        Int(w_wp),
        Int(kn_gamma),
        Int(kn_beta),
        Int(ape16),
        Int(w_wqb),
        Int(w_qb),
        Int(kv_b),
        Int(w_o),
        Int(latent_cache),
        Int(cache_lengths),
        Int(latent_lut),
        Int(row_offsets),
        Int(tail_ring),
        Int(slot_idx),
        Int(k_blocks),
        Int(k_scales),
        Int(index_lut),
        Int(index_cache_lengths),
        Int(pool_row_offsets),
        Int(first_pool),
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
        Int(selection),
        Int(freqs),
    )
    _dsa_layer_prefill[
        num_cores,
        num_heads,
        qk,
        v,
        TOP_K,
        limit,
        scaling,
        attn_scale,
        sinkhorn_iters,
        hc_eps,
        rms_norm_eps,
        epsilon,
        qs_head_scale,
        qs_dim_scale,
        mhc,
        rope_dim,
        selection_width,
        token_indexer,
        moe,
        swiglu_clamp,
    ](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Float16](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[Float32](raw, fix, 4),
        layer_ptr[Float32](raw, fix, 5),
        layer_ptr[Float16](raw, fix, 6),
        layer_ptr[UInt8](raw, fix, 7),
        layer_ptr[UInt8](raw, fix, 8),
        layer_ptr[Float16](raw, fix, 9),
        layer_ptr[Float16](raw, fix, 10),
        layer_ptr[Float16](raw, fix, 11),
        layer_ptr[Float16](raw, fix, 12),
        layer_ptr[Float16](raw, fix, 13),
        layer_ptr[Float16](raw, fix, 14),
        layer_ptr[Float16](raw, fix, 15),
        layer_ptr[Float16](raw, fix, 16),
        layer_ptr[Float16](raw, fix, 17),
        layer_ptr[UInt8](raw, fix, 18),
        layer_ptr[Float16](raw, fix, 19),
        layer_ptr[UInt8](raw, fix, 20),
        layer_ptr[Float16](raw, fix, 21),
        layer_ptr[UInt32](raw, fix, 22),
        layer_ptr[UInt32](raw, fix, 23),
        layer_ptr[UInt32](raw, fix, 24),
        layer_ptr[Float16](raw, fix, 25),
        layer_ptr[UInt32](raw, fix, 26),
        layer_ptr[Int8](raw, fix, 27),
        layer_ptr[Float16](raw, fix, 28),
        layer_ptr[UInt32](raw, fix, 29),
        layer_ptr[UInt32](raw, fix, 30),
        layer_ptr[UInt32](raw, fix, 31),
        layer_ptr[Int32](raw, fix, 32),
        layer_ptr[Float16](raw, fix, 33),
        layer_ptr[Float32](raw, fix, 34),
        layer_ptr[Float32](raw, fix, 35),
        layer_ptr[Float16](raw, fix, 36),
        layer_ptr[Float16](raw, fix, 37),
        layer_ptr[Float32](raw, fix, 38),
        layer_ptr[UInt8](raw, fix, 39),
        layer_ptr[UInt8](raw, fix, 40),
        layer_ptr[UInt8](raw, fix, 41),
        layer_ptr[UInt8](raw, fix, 42),
        layer_ptr[UInt8](raw, fix, 43),
        layer_ptr[UInt8](raw, fix, 44),
        layer_ptr[Int32](raw, fix, 45),
        layer_ptr[Float16](raw, fix, 46),
        hidden,
        q_lora,
        E,
        inter,
        moe_dim,
        rows_per_pass,
        n_ranks,
        latent_max_pages,
        latent_layers,
        index_max_pages,
        index_layers,
        layer_idx,
        unit,
        tokens,
        batch,
        rows_cap,
        b_scratch_bytes,
        mnp,
        prefill_unit,
        scorer_n,
        nch,
        q_tiles,
        score_rows,
        data,
        tcm,
        signals,
        latent_blocks=latent_blocks,
    )


def score_rows_for(tokens: Int, mnp: Int, budget: Int) -> Int:
    """Query rows the token-level indexer scores at a time in a prefill of
    `tokens` rows whose score rows are `mnp` wide: as many as `budget` bytes
    of fp32 scores hold, in whole tiles of the scorer's 16 query rows, at
    least one tile and at most the step."""
    var rows = budget // (mnp * 4) // 16 * 16
    return min(max(rows, 16), align_up(tokens, 16))


def _launch_entry[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    num_ptrs: Int,
    num_ints: Int,
    //,
    kernel: def(*args: *declared_arg_types) thin -> None,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], num_ptrs],
    ints: StaticTuple[Int, num_ints],
    rank: Int,
    n_ranks: Int,
    two_stage_data: Bool,
) raises:
    """Launches `kernel` with `enqueue_layer`, packed."""
    enqueue_layer[kernel, packed=True](
        ctx,
        ptrs,
        ints,
        UInt32(rank),
        UInt32(n_ranks),
        two_stage_data=two_stage_data,
    )


def _dsa_layer_launch[
    num_heads: Int,
    qk: Int,
    v: Int,
    TOP_K: Int,
    limit: Float32,
    scaling: Float32,
    attn_scale: Float32,
    sinkhorn_iters: Int,
    hc_eps: Float32,
    rms_norm_eps: Float32,
    epsilon: Float32,
    qs_head_scale: Float32,
    qs_dim_scale: Float32,
    mhc: Bool = True,
    rope_dim: Int = 0,
    selection_width: Int = 0,
    token_indexer: Bool = False,
    moe: Bool = True,
    swiglu_clamp: Bool = True,
    entry_round: Bool = False,
    num_ptrs: Int = _NPTR,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], num_ptrs],
    hidden: Int,
    q_lora: Int,
    E: Int,
    inter: Int,
    moe_dim: Int,
    latent_max_pages: Int,
    latent_layers: Int,
    index_max_pages: Int,
    index_layers: Int,
    layer_idx: Int,
    rank: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    max_prompt_length: Int,
    max_cache_length: Int,
    score_budget: Int = 0,
    latent_blocks: Int = 0,
    decode_rows: Int = DSA_DECODE_MAX_ROWS,
) raises:
    """Allocates the arena, fills the arena slot of `ptrs` and launches. The
    arena is the decode layout for one token, else the prefill layout for
    `align_up(tokens, PREFILL_ROWS)` rows. The switches are
    `dsa_layer_kernel`'s; GLM-5.3-Flash's (the defaults) launch
    `glm53_dsa_layer_kernel`, any other `dsa_layer_kernel`, whose `ptrs`
    end with the selection and `freqs`.

    A step of `batch` sequences of one token each (`tokens == batch`)
    decodes as rows, every row bit-identical to its sequence decoded alone:
    GLM-5.3-Flash's up to `FLASH_DSA_DECODE_MAX_ROWS` through
    `glm53_dsa_layer_rows_kernel`, and a layer with one residual stream and
    a selection up to `decode_rows` (at most `DSA_DECODE_ROWS_LIMIT`)
    through the decode entry's `multi_row` variant with the decode layout
    for `tokens` rows; any other step of more than one token is a prefill.

    A prefill of the token-level indexer takes `score_rows_for(...)` query
    rows of scores at a time: `score_budget` bytes of them (0 is
    `_INDEX_SCORE_BUDGET`). The arena keeps the whole budget for them at
    any context, so its size does not change with the keys.

    The token-level indexer writes a key on a page whose `latent_lut`
    entry is at or above `latent_blocks` (the latent cache's block count)
    as -1, an unmapped page."""
    comptime flash = mhc and rope_dim == 0 and selection_width == 0 and moe
    comptime pooled = selection_width == 0
    comptime assert num_ptrs == (_NPTR if flash else _NPTR + 2)
    comptime assert pooled or (
        selection_width * 4 <= 65535 and selection_width % 32 == 0
    ), "glm53_dsa_layer: a selection row must fit one descriptor"
    comptime assert not token_indexer or (
        selection_width == GLM53_INDEX_TOPK
    ), "glm53_dsa_layer: the token-level indexer selects 2048 positions"
    check_absorb_dims(num_heads, qk - rope_dim, v, _LAT)
    var rows_per_pass = 1
    comptime if moe:
        rows_per_pass = glm53_moe_rows_per_pass(
            _LAYER_CORES, E, TOP_K, hidden, inter, moe_dim
        )
        if rows_per_pass < 1:
            raise Error("glm53_dsa_layer: one row does not fit a MoE pass")
    # A given or token-indexer selection holds physical rows, which the
    # attention reads with no page table; the pooled path's attention maps
    # positions through its VTCM copy of the table.
    if latent_max_pages <= 0 or (
        pooled and latent_max_pages > _FA_PAGED_MAX_LUT_PAGES_PER_SEQ
    ):
        raise Error(
            "glm53_dsa_layer: max_pages_per_seq ",
            latent_max_pages,
            " is outside 1..",
            _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
        )
    comptime width = GLM53_MLA_SELECTION_WIDTH if pooled else selection_width
    comptime live_blocks = ceildiv(width, GLM53_MLA_PAGE)
    var unit = sparse_decode_cores_per_unit(
        1,
        1,
        min(live_blocks, latent_max_pages),
        _LAYER_CORES,
        True,
    )
    var max_unit: Int
    comptime if pooled:
        max_unit = _max_unit_cores(_LAYER_CORES)
    else:
        max_unit = _max_unit_cores_for(_LAYER_CORES, width)
    if unit > max_unit:
        raise Error("glm53_dsa_layer: ", unit, " cores per unit not compiled")
    # A step of sequences of one token each decodes them as rows; any other
    # step of more than one token is a prefill.
    var multi_row = False
    comptime if flash:
        multi_row = (
            tokens > 1
            and tokens == batch
            and max_prompt_length == 1
            and tokens <= FLASH_DSA_DECODE_MAX_ROWS
        )
    elif not pooled and not mhc:
        multi_row = tokens > 1 and tokens == batch and tokens <= decode_rows
    var prefill = tokens > 1 and not multi_row
    var rows_cap = align_up(tokens, PREFILL_ROWS)
    var b_scratch_bytes = 1
    var mnp = 0
    var prefill_unit = 1
    var scorer_n = 0
    var nch = 1
    var q_tiles = 1
    var score_rows = 0
    var score_arena = 0
    # Keys the longest row sees: the token-level indexer's two merge levels
    # and its VTCM page-table row cover `GLM53_INDEX_TOKEN_MAX_KEYS`.
    var max_keys = max_cache_length + (max_prompt_length if prefill else 1)
    comptime if token_indexer:
        if max_keys > GLM53_INDEX_TOKEN_MAX_KEYS:
            raise Error(
                "glm53_dsa_layer: a context of ",
                max_keys,
                " tokens is past the token indexer's ",
                GLM53_INDEX_TOKEN_MAX_KEYS,
            )
        if latent_blocks <= 0:
            raise Error(
                "glm53_dsa_layer: the token indexer needs latent_blocks"
            )
        if batch > _FA_PAGED_MAX_BATCH:
            raise Error("glm53_dsa_layer: batch ", batch, " is too large")
    var arena_bytes = DsaLayerScratch[
        mhc, rope_dim, pooled, token_indexer, moe
    ](hidden, q_lora, num_heads, qk, v, E, TOP_K, inter, moe_dim).total
    # The decode layout of a step of rows.
    var rows_arena_bytes = arena_bytes
    if multi_row:
        comptime if flash:
            rows_arena_bytes = FlashDsaRowsScratch(
                tokens,
                hidden,
                q_lora,
                num_heads,
                qk,
                v,
                E,
                TOP_K,
                inter,
                moe_dim,
            ).total
        else:
            rows_arena_bytes = DsaLayerScratch[
                mhc, rope_dim, pooled, token_indexer, moe
            ](
                hidden,
                q_lora,
                num_heads,
                qk,
                v,
                E,
                TOP_K,
                inter,
                moe_dim,
                tokens,
            ).total
    if tokens > 1:
        comptime if moe:
            glm53_moe_prefill_check(tokens, E, TOP_K, hidden, inter, moe_dim)
        else:
            dense_ffn_check(hidden, inter)
        comptime if pooled:
            var max_pools = (max_cache_length + max_prompt_length) // _IKP
            if (
                ceildiv(max(max_pools, 1), GLM53_INDEX_SEL_MAXC) * _TOPK
                > GLM53_INDEX_SEL_MAXC
            ):
                raise Error(
                    "glm53_dsa_layer: a context of ",
                    max_pools * _IKP,
                    " tokens needs a second merge level",
                )
            mnp = glm53_index_mnp(index_max_pages * GLM53_INDEX_PAGE)
            if max_pools > 512:
                scorer_n = 512 if max_prompt_length >= 16 else 32
                var units = glm53_scorer_units(
                    scorer_n, max_prompt_length, max_pools, batch, _LAYER_CORES
                )
                nch = units[0]
                q_tiles = units[1]
        prefill_unit = sparse_decode_cores_per_unit(
            tokens,
            1,
            min(live_blocks, latent_max_pages),
            _LAYER_CORES,
            True,
        )
        if prefill_unit > _LAYER_CORES:
            raise Error("glm53_dsa_layer: ", prefill_unit, " cores per unit")
        comptime if pooled or token_indexer:
            b_scratch_bytes = max(
                max_b_scratch_bytes(rows_cap, hidden, _ID),
                max_b_scratch_bytes(rows_cap, q_lora, _IH * _ID),
                max_b_scratch_bytes(rows_cap, qk - rope_dim, _LAT),
                max_b_scratch_bytes(rows_cap, _LAT, v),
            )
        else:
            b_scratch_bytes = max(
                max_b_scratch_bytes(rows_cap, qk - rope_dim, _LAT),
                max_b_scratch_bytes(rows_cap, _LAT, v),
            )
        comptime if token_indexer:
            mnp = glm53_index_mnp(max_keys)
            var others = DsaPrefillScratch[mhc, rope_dim, pooled, True, moe](
                rows_cap,
                hidden,
                q_lora,
                num_heads,
                qk,
                v,
                E,
                TOP_K,
                inter,
                moe_dim,
                mnp,
                b_scratch_bytes,
            ).total
            var budget = (
                score_budget if score_budget > 0 else _INDEX_SCORE_BUDGET
            )
            score_rows = score_rows_for(tokens, mnp, budget)
            score_arena = others + budget
            if max_keys > GLM53_INDEX_TOPK:
                var rows = min(max_prompt_length, score_rows)
                scorer_n = 512 if rows >= 16 else 32
                var units = glm53_scorer_units(
                    scorer_n, rows, max_keys, batch, _LAYER_CORES
                )
                nch = units[0]
                q_tiles = units[1]
        arena_bytes = DsaPrefillScratch[
            mhc, rope_dim, pooled, token_indexer, moe
        ](
            rows_cap,
            hidden,
            q_lora,
            num_heads,
            qk,
            v,
            E,
            TOP_K,
            inter,
            moe_dim,
            mnp,
            b_scratch_bytes,
            score_rows,
        ).total
        arena_bytes = max(arena_bytes, score_arena)
    if multi_row:
        # The rows' layout inside the arena a prefill of as many tokens
        # takes: the runtime replays a recorded launch only when its buffers
        # come back from the pool alike, so a decode step of rows keeps the
        # prefill steps' allocation pattern.
        arena_bytes = max(arena_bytes, rows_arena_bytes)
    var decode_arena_bytes = rows_arena_bytes if multi_row else arena_bytes
    comptime if GLM53_LAYER_STAMP:
        arena_bytes += GLM53_TRACE_BYTES
    var arena = ctx.enqueue_create_buffer[DType.uint8](arena_bytes)
    var all_ptrs = ptrs
    all_ptrs[2] = (
        arena.unsafe_ptr().as_unsafe_any_origin().unsafe_bitcast[NoneType]()
    )
    var ints = StaticTuple[Int, _NINT + 2](
        hidden,
        q_lora,
        E,
        inter,
        moe_dim,
        rows_per_pass,
        n_ranks,
        latent_max_pages,
        latent_layers,
        index_max_pages,
        index_layers,
        layer_idx,
        unit,
        tokens,
        batch,
        rows_cap,
        b_scratch_bytes,
        mnp,
        prefill_unit,
        scorer_n,
        nch,
        q_tiles,
        score_rows,
        latent_blocks,
    )
    var flash_ints = StaticTuple[Int, _NINT](fill=0)
    for i in range(_NINT):
        flash_ints[i] = ints[i]
    if prefill:
        comptime if flash:
            _launch_entry[
                glm53_dsa_layer_prefill_kernel[
                    _LAYER_CORES,
                    num_heads,
                    qk,
                    v,
                    TOP_K,
                    limit,
                    scaling,
                    attn_scale,
                    sinkhorn_iters,
                    hc_eps,
                    rms_norm_eps,
                    epsilon,
                    qs_head_scale,
                    qs_dim_scale,
                ]
            ](ctx, all_ptrs, flash_ints, rank, n_ranks, True)
        else:
            _launch_entry[
                dsa_layer_prefill_kernel[
                    _LAYER_CORES,
                    num_heads,
                    qk,
                    v,
                    TOP_K,
                    limit,
                    scaling,
                    attn_scale,
                    sinkhorn_iters,
                    hc_eps,
                    rms_norm_eps,
                    epsilon,
                    qs_head_scale,
                    qs_dim_scale,
                    mhc,
                    rope_dim,
                    selection_width,
                    token_indexer,
                    moe,
                    swiglu_clamp,
                ]
            ](ctx, all_ptrs, ints, rank, n_ranks, True)
        _ = arena^
        return
    comptime if flash:
        if multi_row:
            _launch_entry[
                glm53_dsa_layer_rows_kernel[
                    _LAYER_CORES,
                    num_heads,
                    qk,
                    v,
                    TOP_K,
                    limit,
                    scaling,
                    attn_scale,
                    sinkhorn_iters,
                    hc_eps,
                    rms_norm_eps,
                    epsilon,
                    qs_head_scale,
                    qs_dim_scale,
                ]
            ](ctx, all_ptrs, flash_ints, rank, n_ranks, False)
            _ = arena^
            return
        _launch_entry[
            glm53_dsa_layer_kernel[
                _LAYER_CORES,
                num_heads,
                qk,
                v,
                TOP_K,
                limit,
                scaling,
                attn_scale,
                sinkhorn_iters,
                hc_eps,
                rms_norm_eps,
                epsilon,
                qs_head_scale,
                qs_dim_scale,
            ]
        ](ctx, all_ptrs, flash_ints, rank, n_ranks, False)
    else:
        var launched = False
        comptime if not pooled and not mhc:
            if multi_row:
                _launch_entry[
                    dsa_layer_kernel[
                        _LAYER_CORES,
                        num_heads,
                        qk,
                        v,
                        TOP_K,
                        limit,
                        scaling,
                        attn_scale,
                        sinkhorn_iters,
                        hc_eps,
                        rms_norm_eps,
                        epsilon,
                        qs_head_scale,
                        qs_dim_scale,
                        mhc,
                        rope_dim,
                        selection_width,
                        token_indexer,
                        moe,
                        swiglu_clamp,
                        entry_round,
                        multi_row=True,
                    ]
                ](ctx, all_ptrs, ints, rank, n_ranks, False)
                launched = True
        if not launched:
            _launch_entry[
                dsa_layer_kernel[
                    _LAYER_CORES,
                    num_heads,
                    qk,
                    v,
                    TOP_K,
                    limit,
                    scaling,
                    attn_scale,
                    sinkhorn_iters,
                    hc_eps,
                    rms_norm_eps,
                    epsilon,
                    qs_head_scale,
                    qs_dim_scale,
                    mhc,
                    rope_dim,
                    selection_width,
                    token_indexer,
                    moe,
                    swiglu_clamp,
                    entry_round,
                ]
            ](ctx, all_ptrs, ints, rank, n_ranks, False)
    comptime if GLM53_LAYER_STAMP:
        # A measurement build writes this launch's slot region (the end of the
        # arena, where the kernel's stamps go) to `GLM53_TRACE_DIR`.
        ctx.synchronize()
        var host = List[UInt8](length=arena_bytes, fill=0)
        ctx.enqueue_copy(host.unsafe_ptr(), arena)
        ctx.synchronize()
        var dir = getenv("GLM53_TRACE_DIR", "/tmp")
        with open(
            String(dir, "/dsa_r", rank, "_", perf_counter_ns(), ".slots.bin"),
            "w",
        ) as f:
            f.write_all(
                Span(host)[
                    decode_arena_bytes : decode_arena_bytes + GLM53_TRACE_BYTES
                ]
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


@always_inline
def _ptr[
    dtype: DType, rank: Int
](t: Some[Tensor]) -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    comptime assert type_of(t).rank == rank
    return (
        t.to_tile_tensor[dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
    )


@extensibility.register("attention.glm53_dsa_layer", DRAGONFLY)
struct Glm53DsaLayer:
    """A DSA layer with an MoE feed-forward as one launch; see the module
    docstring.

    Output `out_streams [1, 4, hidden]` fp16. Values, in kernel order:
    `streams`; the attention site's `fn`, `base`, `scale`, `gamma` (the input
    norm); `q_a_proj` and `kv_a_proj_with_mqa` (MXFP8 grids), the
    `q_a_layernorm` and `kv_a_layernorm` weights (the grids' first axis counts
    `_TILE_ROWS` output rows); the indexer's `wk`,
    `index_kpool_compress_gate` and `weights_proj` (fp16 `[N, hidden]`), the
    `k_norm` weight and bias, `index_kpool_compress_ape` `[4, 128]` (all
    fp16, as stored) and `wq_b`; `q_b_proj` (MXFP8), `kv_b_proj` (fp16
    `[heads * (qk + v), 512]`) and `o_proj` (MXFP8); then the caches as
    `attention.glm53.dsa` takes them: the latent leaf's `kv_blocks`
    (mutated), `cache_lengths` and `kv_lookup_table`, `input_row_offsets`,
    the `tail_ring` (mutated) and `slot_idx`, the index leaf's `k_blocks` and
    `k_scales` (both mutated) and `kv_lookup_table`, and the `layer_idx`
    scalar; the feed-forward site's `fn`, `base`, `scale`, `gamma`; then
    `moe.glm53.decode`'s `gate_weight`, `bias` and six grids, then the
    prefill stages' `index_cache_lengths`, `pool_row_offsets`, `first_pool`
    (`attention.glm53.dsa`'s) and its host scalars `max_prompt_length` and
    `max_cache_length`. Parameters: `attention.glm53.dsa`'s (`num_heads`, `scale`, `epsilon`,
    `qs_head_scale`, `qs_dim_scale`), the head's `qk_head_dim` and
    `v_head_dim`, `moe.glm53.decode`'s, the mHC site's (`sinkhorn_iters`,
    `hc_eps`, `rms_norm_eps`, also the two input norms') and `rank_id`,
    `num_ranks` of the collectives."""

    @staticmethod
    def execute[
        num_heads: Int,
        qk_head_dim: Int,
        v_head_dim: Int,
        scale: Float32,
        epsilon: Float32,
        qs_head_scale: Float32,
        qs_dim_scale: Float32,
        top_k: Int,
        shared_dim: Int,
        moe_dim: Int,
        swiglu_limit: Float32,
        routed_scaling_factor: Float32,
        sinkhorn_iters: Int = 20,
        hc_eps: Float32 = 1e-6,
        rms_norm_eps: Float32 = 1e-5,
        rank_id: Int = 0,
        num_ranks: Int = 1,
    ](
        out_streams: Some[Output & Tensor],
        streams: Some[Input & Tensor],
        attn_fn: Some[Input & Tensor],
        attn_base: Some[Input & Tensor],
        attn_scale: Some[Input & Tensor],
        attn_gamma: Some[Input & Tensor],
        q_a_proj: Some[Input & Tensor],
        kv_a_proj: Some[Input & Tensor],
        q_a_gamma: Some[Input & Tensor],
        kv_a_gamma: Some[Input & Tensor],
        wk: Some[Input & Tensor],
        compress_gate: Some[Input & Tensor],
        weights_proj: Some[Input & Tensor],
        k_norm_weight: Some[Input & Tensor],
        k_norm_bias: Some[Input & Tensor],
        ape: Some[Input & Tensor],
        wq_b: Some[Input & Tensor],
        q_b_proj: Some[Input & Tensor],
        kv_b_proj: Some[Input & Tensor],
        o_proj: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        tail_ring: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        k_scales: Some[MutableInput & Tensor],
        index_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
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
        index_cache_lengths: Some[Input & Tensor],
        pool_row_offsets: Some[Input & Tensor],
        first_pool: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "attention.glm53_dsa_layer"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime assert (
            top_k > 0 and shared_dim > 0 and moe_dim > 0 and num_heads > 0
        ), "glm53_dsa_layer: top_k, shared_dim, moe_dim, num_heads must be > 0"
        var hidden = Int(streams.shape()[2].value())
        var q_lora = Int(q_a_gamma.shape()[0].value())
        var E = Int(gate_weight.shape()[0].value())
        var batch = Int(cache_lengths.shape()[0].value())
        if (
            Int(streams.shape()[0].value()) < 1
            or batch < 1
            or Int(input_row_offsets.shape()[0].value()) != batch + 1
            or Int(index_cache_lengths.shape()[0].value()) != batch
            or Int(pool_row_offsets.shape()[0].value()) != batch + 1
            or Int(first_pool.shape()[0].value()) != batch
        ):
            raise Error(name, ": inconsistent row or sequence counts")
        if Int(streams.shape()[1].value()) != HC_MULT:
            raise Error(name, ": streams must be [1, ", HC_MULT, ", hidden]")
        if (
            Int(q_b_proj.shape()[0].value()) * _TILE_ROWS
            != num_heads * qk_head_dim
            or Int(o_proj.shape()[0].value()) * _TILE_ROWS != hidden
            or Int(kv_b_proj.shape()[0].value())
            != num_heads * (qk_head_dim + v_head_dim)
            or Int(kv_b_proj.shape()[1].value()) != GLM53_MLA_LATENT_DIM
            or Int(q_a_proj.shape()[0].value()) * _TILE_ROWS != q_lora
            or Int(kv_a_proj.shape()[0].value()) * _TILE_ROWS
            != GLM53_MLA_LATENT_DIM
            or Int(wk.shape()[0].value()) != GLM53_INDEX_DIM
            or Int(compress_gate.shape()[0].value()) != GLM53_INDEX_DIM
            or Int(weights_proj.shape()[0].value()) != GLM53_INDEX_HEADS
            or Int(wq_b.shape()[0].value())
            != GLM53_INDEX_HEADS * GLM53_INDEX_DIM
        ):
            raise Error(name, ": a projection's rows are off")
        if hidden % 64 != 0 or q_lora % 64 != 0:
            raise Error(name, ": hidden and q_lora must be multiples of 64")
        if num_ranks > 1:
            _ar_require_pow2[name](num_ranks)
        if hidden > QSHMEM_ALLREDUCE_MAX_ELEMS:
            raise Error(name, ": the collective payload exceeds one slot")
        if (
            Int(gate_weight.shape()[1].value()) != hidden
            or Int(bias.shape()[0].value()) != E
        ):
            raise Error(name, ": the router must be [E, hidden] and [E]")
        _dsa_layer_launch[
            num_heads,
            qk_head_dim,
            v_head_dim,
            top_k,
            swiglu_limit,
            routed_scaling_factor,
            scale,
            sinkhorn_iters,
            hc_eps,
            rms_norm_eps,
            epsilon,
            qs_head_scale,
            qs_dim_scale,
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
                _p[.uint8, 2](q_a_proj),
                _p[.uint8, 2](kv_a_proj),
                _p[.float16, 1](q_a_gamma),
                _p[.float16, 1](kv_a_gamma),
                _p[.float16, 2](wk),
                _p[.float16, 2](compress_gate),
                _p[.float16, 2](weights_proj),
                _p[.float16, 1](k_norm_weight),
                _p[.float16, 1](k_norm_bias),
                _p[.float16, 2](ape),
                _p[.float16, 2](wq_b),
                _p[.uint8, 2](q_b_proj),
                _p[.float16, 2](kv_b_proj),
                _p[.uint8, 2](o_proj),
                _p[.float16, 6](kv_blocks),
                _p[.uint32, 1](cache_lengths),
                _p[.uint32, 2](kv_lookup_table),
                _p[.uint32, 1](input_row_offsets),
                _p[.float16, 4](tail_ring),
                _p[.uint32, 1](slot_idx),
                _p[.int8, 6](k_blocks),
                _p[.float16, 6](k_scales),
                _p[.uint32, 2](index_lookup_table),
                _p[.uint32, 1](index_cache_lengths),
                _p[.uint32, 1](pool_row_offsets),
                _p[.int32, 1](first_pool),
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
            q_lora,
            E,
            shared_dim,
            moe_dim,
            Int(kv_lookup_table.shape()[1].value()),
            Int(kv_blocks.shape()[2].value()),
            Int(index_lookup_table.shape()[1].value()),
            Int(k_blocks.shape()[2].value()),
            Int(layer_idx),
            rank_id,
            num_ranks,
            Int(streams.shape()[0].value()),
            batch,
            Int(_ptr[.uint32, 1](max_prompt_length).unsafe_offset(0)[]),
            Int(_ptr[.uint32, 1](max_cache_length).unsafe_offset(0)[]),
        )


def _plain_dsa_layer[
    name: StaticString,
    num_heads: Int,
    qk_head_dim: Int,
    v_head_dim: Int,
    rope_dim: Int,
    scale: Float32,
    epsilon: Float32,
    rms_norm_eps: Float32,
    top_k: Int,
    inter_dim: Int,
    moe_dim: Int,
    swiglu_limit: Float32,
    routed_scaling_factor: Float32,
    moe: Bool,
    rank_id: Int,
    num_ranks: Int,
    token_indexer: Bool,
    qs_head_scale: Float32,
    qs_dim_scale: Float32,
    entry_round: Bool = False,
](
    var ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR + 2],
    output: Some[Tensor],
    x: Some[Tensor],
    attn_gamma: Some[Tensor],
    q_a_proj: Some[Tensor],
    kv_a_proj: Some[Tensor],
    q_a_gamma: Some[Tensor],
    kv_a_gamma: Some[Tensor],
    q_b_proj: Some[Tensor],
    kv_b_proj: Some[Tensor],
    o_proj: Some[Tensor],
    kv_blocks: Some[Tensor],
    cache_lengths: Some[Tensor],
    kv_lookup_table: Some[Tensor],
    input_row_offsets: Some[Tensor],
    layer_idx: UInt32,
    ffn_gamma: Some[Tensor],
    gate_weight: Some[Tensor],
    bias: Some[Tensor],
    shared_gate: Some[Tensor],
    shared_up: Some[Tensor],
    shared_down: Some[Tensor],
    experts_gate: Some[Tensor],
    experts_up: Some[Tensor],
    experts_down: Some[Tensor],
    selection: Some[Tensor],
    freqs: Some[Tensor],
    max_prompt_length: Some[Tensor],
    max_cache_length: Some[Tensor],
    index_max_pages: Int,
    index_layers: Int,
    ctx: DeviceContext,
) raises:
    """Checks the operands `DsaLayer` and `DsaLayerIndexed` share, fills
    their pointer slots in `ptrs` (the caller's own slots already set) and
    launches `dsa_layer_kernel` or `dsa_layer_prefill_kernel`."""
    comptime if not ctx.target.is_accelerator():
        raise Error(
            name, ": unsupported target ", ctx.target.device_kind_label()
        )
    comptime assert (
        top_k > 0 and inter_dim > 0 and moe_dim > 0 and num_heads > 0
    ), "dsa_layer: top_k, inter_dim, moe_dim, num_heads must be > 0"
    comptime assert rope_dim > 0, "dsa_layer: rope_dim must be > 0"
    var tokens = Int(x.shape()[0].value())
    var hidden = Int(x.shape()[1].value())
    var q_lora = Int(q_a_gamma.shape()[0].value())
    var E = Int(gate_weight.shape()[0].value())
    var batch = Int(cache_lengths.shape()[0].value())
    var max_prompt = Int(_ptr[.uint32, 1](max_prompt_length).unsafe_offset(0)[])
    var max_cache = Int(_ptr[.uint32, 1](max_cache_length).unsafe_offset(0)[])
    if (
        tokens < 1
        or batch < 1
        or Int(input_row_offsets.shape()[0].value()) != batch + 1
        or Int(kv_lookup_table.shape()[0].value()) != batch
        or Int(output.shape()[0].value()) != tokens
        or Int(output.shape()[1].value()) != hidden
    ):
        raise Error(name, ": inconsistent row or sequence counts")
    if (
        Int(q_b_proj.shape()[0].value()) * _TILE_ROWS != num_heads * qk_head_dim
        or Int(o_proj.shape()[0].value()) * _TILE_ROWS != hidden
        or Int(kv_b_proj.shape()[0].value())
        != num_heads * (qk_head_dim - rope_dim + v_head_dim)
        or Int(kv_b_proj.shape()[1].value()) != _LAT
        or Int(q_a_proj.shape()[0].value()) * _TILE_ROWS != q_lora
        or Int(kv_a_proj.shape()[0].value()) * _TILE_ROWS != _LAT + rope_dim
    ):
        raise Error(name, ": a projection's rows are off")
    if hidden % 64 != 0 or q_lora % 64 != 0:
        raise Error(name, ": hidden and q_lora must be multiples of 64")
    if num_ranks > 1:
        _ar_require_pow2[name](num_ranks)
    if hidden > QSHMEM_ALLREDUCE_MAX_ELEMS:
        raise Error(name, ": the collective payload exceeds one slot")
    comptime if moe:
        if (
            Int(gate_weight.shape()[1].value()) != hidden
            or Int(bias.shape()[0].value()) != E
        ):
            raise Error(name, ": the router must be [E, hidden] and [E]")
    if (
        Int(freqs.shape()[1].value()) != rope_dim
        or Int(freqs.shape()[0].value()) < max_cache + max_prompt
    ):
        raise Error(
            name,
            ": freqs must be [positions, ",
            rope_dim,
            "] with positions >= max_cache_length + max_prompt_length",
        )
    if (
        Int(selection.shape()[0].value()) != tokens
        or Int(selection.shape()[1].value()) != GLM53_INDEX_TOPK
    ):
        raise Error(
            name, ": selection must be [tokens, ", GLM53_INDEX_TOPK, "]"
        )
    ptrs[1] = _p[.float16, 2](output)
    ptrs[6] = _p[.float16, 1](attn_gamma)
    ptrs[7] = _p[.uint8, 2](q_a_proj)
    ptrs[8] = _p[.uint8, 2](kv_a_proj)
    ptrs[9] = _p[.float16, 1](q_a_gamma)
    ptrs[10] = _p[.float16, 1](kv_a_gamma)
    ptrs[18] = _p[.uint8, 2](q_b_proj)
    ptrs[19] = _p[.float16, 2](kv_b_proj)
    ptrs[20] = _p[.uint8, 2](o_proj)
    ptrs[21] = _p[.float16, 6](kv_blocks)
    ptrs[22] = _p[.uint32, 1](cache_lengths)
    ptrs[23] = _p[.uint32, 2](kv_lookup_table)
    ptrs[24] = _p[.uint32, 1](input_row_offsets)
    ptrs[36] = _p[.float16, 1](ffn_gamma)
    ptrs[37] = _p[.float16, 2](gate_weight)
    ptrs[38] = _p[.float32, 1](bias)
    ptrs[39] = _p[.uint8, 2](shared_gate)
    ptrs[40] = _p[.uint8, 2](shared_up)
    ptrs[41] = _p[.uint8, 2](shared_down)
    ptrs[42] = _p[.uint8, 3](experts_gate)
    ptrs[43] = _p[.uint8, 3](experts_up)
    ptrs[44] = _p[.uint8, 3](experts_down)
    ptrs[45] = _p[.int32, 2](selection)
    ptrs[46] = _p[.float16, 2](freqs)
    _dsa_layer_launch[
        num_heads,
        qk_head_dim,
        v_head_dim,
        top_k,
        swiglu_limit,
        routed_scaling_factor,
        scale,
        20,
        Float32(1e-6),
        rms_norm_eps,
        epsilon,
        qs_head_scale,
        qs_dim_scale,
        mhc=False,
        entry_round=entry_round,
        rope_dim=rope_dim,
        selection_width=GLM53_INDEX_TOPK,
        token_indexer=token_indexer,
        moe=moe,
        swiglu_clamp=swiglu_limit > 0,
        num_ptrs=_NPTR + 2,
    ](
        ctx,
        ptrs,
        hidden,
        q_lora,
        E,
        inter_dim,
        moe_dim,
        Int(kv_lookup_table.shape()[1].value()),
        Int(kv_blocks.shape()[2].value()),
        index_max_pages,
        index_layers,
        Int(layer_idx),
        rank_id,
        num_ranks,
        tokens,
        batch,
        max_prompt,
        max_cache,
        latent_blocks=Int(kv_blocks.shape()[0].value()),
    )


@extensibility.register("attention.dsa_layer", DRAGONFLY)
struct DsaLayer:
    """A DSA layer that reads a given selection (a "shared" layer) as one
    launch, for decode and prefill: one plain residual stream, MLA's rope part
    rotated in the layer and a 2048-wide selection of physical latent-cache
    rows (`dsa_layer_kernel[mhc=False, selection_width=2048]`).

    Output `output [T, hidden]` fp16. Values, in order: `x [T, hidden]` fp16;
    the input norm's weight; `q_a_proj` and `kv_a_proj_with_mqa` (MXFP8
    grids, the first axis counts `_TILE_ROWS` output rows, `512 + rope_dim`
    of them for `kv_a_proj`), the `q_a_layernorm` and `kv_a_layernorm`
    weights; `q_b_proj` (MXFP8), `kv_b_proj` (fp16
    `[heads * (qk - rope + v), 512]`) and `o_proj` (MXFP8); the latent leaf's
    `kv_blocks` (mutated), `cache_lengths` and `kv_lookup_table`,
    `input_row_offsets` and the `layer_idx` scalar; the post-attention norm's
    weight, the router's `gate_weight [E, hidden]` and `bias [E]` fp32 and
    six grids (the shared expert's MXFP8 grids, the routed experts' MXFP4
    stacks; with `moe` False the dense MLP's MXFP8 grids in the shared
    expert's slots, the router and experts one-element placeholders); the
    selection `[T, 2048]` int32; `freqs [positions, rope_dim]` fp16; and the
    host scalars `max_prompt_length` and `max_cache_length`.

    Parameters: the heads on this device (`num_heads`), `qk_head_dim` (rope
    part included), `v_head_dim`, `rope_dim`, the softmax `scale`, `epsilon`
    of the `q_a` and latent norms, `rms_norm_eps` of the two input norms,
    the MoE's `top_k`, `inter_dim` (the shared expert's or the dense MLP's
    width on this device), `moe_dim`, `swiglu_limit` (0 clamps nothing),
    `routed_scaling_factor`, `moe` and the collectives' `rank_id` and
    `num_ranks`. `entry_round`: the attention site's all-reduce waits for
    every peer's entry first, for a pipeline stage's launch that can follow a
    device-to-device copy (`qshmem_allreduce_put_body`)."""

    @staticmethod
    def execute[
        num_heads: Int,
        qk_head_dim: Int,
        v_head_dim: Int,
        rope_dim: Int,
        scale: Float32,
        epsilon: Float32,
        rms_norm_eps: Float32,
        top_k: Int,
        inter_dim: Int,
        moe_dim: Int,
        swiglu_limit: Float32,
        routed_scaling_factor: Float32,
        moe: Bool,
        rank_id: Int = 0,
        num_ranks: Int = 1,
        entry_round: Bool = False,
    ](
        output: Some[Output & Tensor],
        x: Some[Input & Tensor],
        attn_gamma: Some[Input & Tensor],
        q_a_proj: Some[Input & Tensor],
        kv_a_proj: Some[Input & Tensor],
        q_a_gamma: Some[Input & Tensor],
        kv_a_gamma: Some[Input & Tensor],
        q_b_proj: Some[Input & Tensor],
        kv_b_proj: Some[Input & Tensor],
        o_proj: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        layer_idx: UInt32,
        ffn_gamma: Some[Input & Tensor],
        gate_weight: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        shared_gate: Some[Input & Tensor],
        shared_up: Some[Input & Tensor],
        shared_down: Some[Input & Tensor],
        experts_gate: Some[Input & Tensor],
        experts_up: Some[Input & Tensor],
        experts_down: Some[Input & Tensor],
        selection: Some[Input & Tensor],
        freqs: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        # Slots the layer does not read take a live operand.
        var ptrs = StaticTuple[
            Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR + 2
        ](fill=_p[.float16, 2](x))
        _plain_dsa_layer[
            "attention.dsa_layer",
            num_heads,
            qk_head_dim,
            v_head_dim,
            rope_dim,
            scale,
            epsilon,
            rms_norm_eps,
            top_k,
            inter_dim,
            moe_dim,
            swiglu_limit,
            routed_scaling_factor,
            moe,
            rank_id,
            num_ranks,
            False,
            Float32(1.0),
            Float32(1.0),
            entry_round,
        ](
            ptrs,
            output,
            x,
            attn_gamma,
            q_a_proj,
            kv_a_proj,
            q_a_gamma,
            kv_a_gamma,
            q_b_proj,
            kv_b_proj,
            o_proj,
            kv_blocks,
            cache_lengths,
            kv_lookup_table,
            input_row_offsets,
            layer_idx,
            ffn_gamma,
            gate_weight,
            bias,
            shared_gate,
            shared_up,
            shared_down,
            experts_gate,
            experts_up,
            experts_down,
            selection,
            freqs,
            max_prompt_length,
            max_cache_length,
            1,
            1,
            ctx,
        )


@extensibility.register("attention.dsa_layer.indexed", DRAGONFLY)
struct DsaLayerIndexed:
    """`attention.dsa_layer` with its own token-level indexer (a "full"
    layer, `token_indexer=True`): it stores the step's index keys and writes
    the selection it then reads, for the next shared layers.

    Outputs `output [T, hidden]` fp16 and `selection [T, 2048]` int32
    (physical latent-cache rows, -1 empty). Values: `attention.dsa_layer`'s
    up to the experts, then the indexer's `wk [128, hidden]`,
    `weights_proj [32, hidden]`, the `k_norm` weight and bias `[128]` and
    `wq_b [4096, q_lora]` (all fp16), the index leaf's `k_blocks` int8 and
    `k_scales` fp16 (both mutated), `kv_lookup_table` and `cache_lengths`,
    then `freqs` and the host scalars `max_prompt_length` and
    `max_cache_length`. The kernel's one `layer_idx` addresses the latent and
    the index leaf. Parameters: `attention.dsa_layer`'s and the indexer's
    `qs_head_scale` (`index_n_heads^-0.5`) and `qs_dim_scale`
    (`index_head_dim^-0.5`). `entry_round`: the attention site's all-reduce
    waits for every peer's entry first, for a pipeline stage's launch that can
    follow a device-to-device copy (`qshmem_allreduce_put_body`)."""

    @staticmethod
    def execute[
        num_heads: Int,
        qk_head_dim: Int,
        v_head_dim: Int,
        rope_dim: Int,
        scale: Float32,
        epsilon: Float32,
        rms_norm_eps: Float32,
        top_k: Int,
        inter_dim: Int,
        moe_dim: Int,
        swiglu_limit: Float32,
        routed_scaling_factor: Float32,
        moe: Bool,
        qs_head_scale: Float32,
        qs_dim_scale: Float32,
        rank_id: Int = 0,
        num_ranks: Int = 1,
        entry_round: Bool = False,
    ](
        output: Some[Output & Tensor],
        selection: Some[Output & Tensor],
        x: Some[Input & Tensor],
        attn_gamma: Some[Input & Tensor],
        q_a_proj: Some[Input & Tensor],
        kv_a_proj: Some[Input & Tensor],
        q_a_gamma: Some[Input & Tensor],
        kv_a_gamma: Some[Input & Tensor],
        q_b_proj: Some[Input & Tensor],
        kv_b_proj: Some[Input & Tensor],
        o_proj: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        layer_idx: UInt32,
        ffn_gamma: Some[Input & Tensor],
        gate_weight: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        shared_gate: Some[Input & Tensor],
        shared_up: Some[Input & Tensor],
        shared_down: Some[Input & Tensor],
        experts_gate: Some[Input & Tensor],
        experts_up: Some[Input & Tensor],
        experts_down: Some[Input & Tensor],
        wk: Some[Input & Tensor],
        weights_proj: Some[Input & Tensor],
        k_norm_weight: Some[Input & Tensor],
        k_norm_bias: Some[Input & Tensor],
        wq_b: Some[Input & Tensor],
        k_blocks: Some[MutableInput & Tensor],
        k_scales: Some[MutableInput & Tensor],
        index_lookup_table: Some[Input & Tensor],
        index_cache_lengths: Some[Input & Tensor],
        freqs: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        max_cache_length: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "attention.dsa_layer.indexed"
        var q_lora = Int(q_a_gamma.shape()[0].value())
        var hidden = Int(x.shape()[1].value())
        var batch = Int(cache_lengths.shape()[0].value())
        if (
            Int(wk.shape()[0].value()) != _ID
            or Int(wk.shape()[1].value()) != hidden
            or Int(weights_proj.shape()[0].value()) != _IH
            or Int(weights_proj.shape()[1].value()) != hidden
            or Int(wq_b.shape()[0].value()) != _IH * _ID
            or Int(wq_b.shape()[1].value()) != q_lora
        ):
            raise Error(name, ": an indexer projection's shape is off")
        if (
            Int(index_lookup_table.shape()[0].value()) != batch
            or Int(index_cache_lengths.shape()[0].value()) != batch
        ):
            raise Error(name, ": inconsistent sequence counts")
        var ptrs = StaticTuple[
            Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR + 2
        ](fill=_p[.float16, 2](x))
        ptrs[11] = _p[.float16, 2](wk)
        ptrs[13] = _p[.float16, 2](weights_proj)
        ptrs[14] = _p[.float16, 1](k_norm_weight)
        ptrs[15] = _p[.float16, 1](k_norm_bias)
        ptrs[17] = _p[.float16, 2](wq_b)
        ptrs[27] = _p[.int8, 6](k_blocks)
        ptrs[28] = _p[.float16, 6](k_scales)
        ptrs[29] = _p[.uint32, 2](index_lookup_table)
        ptrs[30] = _p[.uint32, 1](index_cache_lengths)
        _plain_dsa_layer[
            name,
            num_heads,
            qk_head_dim,
            v_head_dim,
            rope_dim,
            scale,
            epsilon,
            rms_norm_eps,
            top_k,
            inter_dim,
            moe_dim,
            swiglu_limit,
            routed_scaling_factor,
            moe,
            rank_id,
            num_ranks,
            True,
            qs_head_scale,
            qs_dim_scale,
            entry_round,
        ](
            ptrs,
            output,
            x,
            attn_gamma,
            q_a_proj,
            kv_a_proj,
            q_a_gamma,
            kv_a_gamma,
            q_b_proj,
            kv_b_proj,
            o_proj,
            kv_blocks,
            cache_lengths,
            kv_lookup_table,
            input_row_offsets,
            layer_idx,
            ffn_gamma,
            gate_weight,
            bias,
            shared_gate,
            shared_up,
            shared_down,
            experts_gate,
            experts_up,
            experts_down,
            selection,
            freqs,
            max_prompt_length,
            max_cache_length,
            Int(index_lookup_table.shape()[1].value()),
            Int(k_blocks.shape()[2].value()),
            ctx,
        )
