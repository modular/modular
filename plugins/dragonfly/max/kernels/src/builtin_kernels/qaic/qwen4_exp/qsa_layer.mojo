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
"""`qwen4_exp.qsa_layer`: one device's share of a qwen4_exp QSA (selected
attention) decoder layer as one custom op, decode and prefill routed by the
token count inside the launcher (T7; the shape of `gdn_layer.mojo`)."""

import extensibility
from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TileTensorable,
)

from std.math import ceildiv
from std.sys.defines import get_defined_bool
from std.utils import StaticTuple

from max.gpu.host import DeviceContext
from qaic_max.sync import _syncht, participates
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
)

from ..attention.msa_prefill import (
    QSA_DENSE_PAGE,
    _MSA_SORT_MAX_POS,
    _msa_selected_body,
    _qsa_msa_dense_body,
)
from ..attention._mha_per_tile_split_barrier import FA_THREAD_MASK_SB
from ..attention.qsa.block_score import (
    QSA_SCORE_HMX_KEY_TILE,
    qsa_block_score_decode_hvx,
    qsa_block_score_pool_npu_hmx,
)
from ..attention.qsa.compress_keys import (
    qsa_compress_keys_pool_npu,
    qsa_compress_map_granules,
)
from ..kv_cache.deferred import KV_MAP_GRANULE_BUDGET
from .._device import DRAGONFLY
from ..state_space.deferred_state import (
    deferred_pool,
    deferred_pool_bytes,
    deferred_units,
)
from ..glm53.layer_common import (
    F16Ptr,
    I32Ptr,
    U8Ptr,
    U32Ptr,
    Scratch,
    core_barrier,
    enqueue_layer,
    layer_ptr,
    gemm_fp16_stage,
    gemm_mxfp8_stage,
    max_b_scratch_bytes,
    prefetch_code_first,
    prefetch_code_more,
    prefetch_code_rest,
    region,
)
from ..glm53.layer_trace import (
    GLM53_TRACE_BYTES,
    DRAGONFLY_LAYER_STAMP,
    _read_utimer,
    ST_QL_ATTENTION,
    ST_QL_AR_A,
    ST_QL_BAR_HC_A_WRITE,
    ST_QL_BAR_COMPRESS,
    ST_QL_BAR_IDXK,
    ST_QL_BAR_MOE,
    ST_QL_BAR_PROJ,
    ST_QL_BAR_SCORE,
    ST_QL_BLOCK_SCORE,
    ST_QL_COMPRESS_KEYS,
    ST_QL_GATE,
    ST_QL_GEMV_INDEX,
    ST_QL_GEMV_K,
    ST_QL_GEMV_O,
    ST_QL_GEMV_Q,
    ST_QL_GEMV_V,
    ST_QL_HC_A_NORM,
    ST_QL_HC_A_READ,
    ST_QL_HC_A_WRITE,
    ST_QL_HC_B_NORM,
    ST_QL_HC_B_READ,
    ST_QL_HC_B_WRITE,
    ST_QL_INDEX_Q_NORM,
    ST_QL_INDEX_ROPE,
    ST_QL_INDEX_ROPE_STORE,
    ST_QL_QK_PREP,
    ST_QL_ROPE_STORE,
    ST_QL_SELECT,
    ST_QE_AR,
    glm53_stamp,
    glm53_stamp_close,
    glm53_stamp_open,
)
from ..qshmem_allreduce import _ar_require_pow2
from ..rope_split_store import (
    rope_split_store_paged_ragged_rows_device,
    mxint8_block,
    mxint8_row_stride,
)
from ..matmul.matmul_multi import (
    MultiSegs,
    matmul_hmx_multi_stage,
)
from ..utils import DRAGONFLY_NUM_CORES, global_barrier
from qaic_max.dma import DMAOps
from .ar_2stage import (
    qwen4_exp_allreduce_2stage,
    qwen4_exp_ar_balanced,
    qwen4_exp_ar_slot_elems,
)
from .gdn_proj import gdn_gemv_mxfp8_prestaged
from .hc_site import (
    HCA_NEXT_RESIDENT,
    HCA_PREFETCH_NEXT,
    HCA_RESIDENT_VALID,
    HC_DECODE_MAX_ROWS,
    HcSiteScratch,
    HcsPrefetch,
    hc_once_for,
    hcs_prefetch_begin,
    hcs_prefetch_wait,
    WF_DENSE_MX8,
    WF_EXPERT_MX4,
    WF_SHARED_MX8,
    _gemv_rows,
    _gemv_rows_prestaged,
    _stage_x,
    _x_slot,
    check_mx8_grid,
    hc_down_prefetch_begin,
    hc_down_prefetch_wait,
    hc_prefill_b_scratch_bytes,
    hc_read_decode_body,
    hc_read_prefill_body,
    hc_write_body,
    qwen4_exp_allreduce_end,
    qwen4_exp_allreduce_phase,
)
from .launch_slice import (
    QWEN4_EXP_PACK_LAYERS,
    enqueue_layer_extents,
    flush_map_window,
    page_window,
    prefix_window_len,
    row_prefix_rows,
    row_window,
    window_slot,
    windows_shrink_map,
)
from .layer_arena import prefill_row_class, dragonfly_layer_decode_arena
from .sp_hc import (
    qwen4_exp_sp_allgather,
    qwen4_exp_sp_hc_active,
    qwen4_exp_sp_reduce_scatter,
    sp_hc_arena_bytes,
    sp_hc_flags,
    sp_hc_last,
    sp_hc_on,
    sp_hc_pre,
    sp_hc_slice,
)
from .moe_layer import (
    MoeLayerScratch,
    check_moe_half,
    moe_half_body,
    moe_router_prefetch_begin,
    moe_router_prefetch_wait,
    SharedHandles,
    moe_shared_prefetch_begin,
    moe_shared_prefetch_wait,
    QWEN4_EXP_MOE_MAX_ROWS,
    qwen4_exp_moe_max_rows,
    qwen4_exp_write_row_ids,
)
from ..ffn_mega_moe.ffn_layer_gemv import (
    FFN_W_MXFP4,
    FFN_W_MXFP6,
    FFN_W_MXFP8,
)
from .moe_prefill import (
    MOE_PREFILL_MEGA_BIT,
    MOE_PREFILL_ROLES_BIT,
    moe_prefill_mega_flags,
    qwen4_exp_moe_prefill_body,
    qwen4_exp_moe_prefill_bytes,
    qwen4_exp_moe_prefill_mega_body,
    qwen_mega_plan,
)
from .qsa_prefill import (
    QSA_ROW_LUT_WORDS,
    QSA_V3_LONG_PAGES,
    QSA_V3_MAX_ROWS,
    qsa_prefill_row_stage,
    QSA_V3_PAGES,
    qsa_score_select_prefill_body,
    qsa_score_select_prefill_stream_body,
)
from .qsa_attn_decode import (
    QSA_KV_MAP_BUDGET,
    QSA_KV_MAP_GRANULES,
    qsa_attn_decode_merge_gate_stage,
    qsa_attn_decode_partial_stage,
    qsa_attn_partial_row_floats,
)
from .qsa_select import qsa_select_body
from .decode_dispatch import (
    ARM_HMX,
    HVX_GROUP_ROWS,
    STAGE_HC,
    STAGE_OUT_PROJ,
    STAGE_QSA_PROJ,
    any_hmx_arm,
    dense_arm,
    decode_hmx_mx8,
    decode_hmx_qsa_proj,
    hc_read_decode_hmx,
)
from .vtcm_map import NEXT_HCA_DOWN_SLOT
from .qsa_stages import (
    qsa_gate_stage,
    qsa_index_fast,
    qsa_index_prefetch_stage,
    qsa_index_q_norm_stage,
    qsa_index_rope_stage,
    qsa_index_rope_store_stage,
    qsa_qk_prep_stage,
    qsa_rope_store_stage,
    qsa_store_index_key_i8_stage,
    qsa_store_index_key_stage,
    QSA_STORE_MAP_GRANULES,
)
from ..glm53.indexer import I8Ptr

comptime _LAYER_CORES: Int = DRAGONFLY_NUM_CORES
comptime _NPTR: Int = 44
"""Pointer arguments of the layer kernels, in signature order. The 43rd is
`rope_base` and the 44th the int8 index cache's scales (`idx_scales`; a
scratch element with an fp16 cache)."""
comptime _NINT: Int = 29
"""Ints of every kernel. After `pool_stride` come the windowed views' biases,
then the deferred pools' counts `kv_elems`, `idx_bytes`, `scales_elems`,
`pool_elems` in 64-element (`idx_bytes`: 64-byte) units, read when deferred."""
comptime _FLAG_I: Int = 19
"""The `hca_flags` / prefill knob word among the ints."""
comptime _FREQS_PTR: Int = 12
comptime _IDX_ROTARY_PTR: Int = 16
comptime _KV_PTR: Int = 18
comptime _IDX_PTR: Int = 21
comptime _POOLED_PTR: Int = 27
comptime _SCALES_PTR: Int = 43
"""The window-able slots among the pointer arguments: the two rotary tables
(prefix windows, no bias) and the cache views."""
comptime _ARENA_PTR: Int = 2
"""The slot the launcher fills with the arena."""
comptime _WIDTH: Int = 2051
"""Selection width: `4 * block_topk + ratio - 1`."""
comptime _SPARE_BLOCKS: Int = 512
"""Padding columns after `max_blocks` in the block scores (`block_topk`)."""
comptime _MAX_FORWARD_TOKENS: Int = 8192
"""Most tokens one prefill launch takes (`serving_config.MAX_FORWARD_TOKENS`):
a per-forward bound set by the mapping window, not by `max_length`. Longer
prompts run as chunks of at most this many tokens."""
comptime QSA_PREFILL_SORT_SELECTION: Bool = get_defined_bool[
    "QSA_PREFILL_SORT_SELECTION", False
]()
"""The prefill launch's selected attention visits each token's selection in
position order, which coalesces its K/V gathers into page runs; decode keeps
the selector's order."""
comptime QSA_PF_KNOB_V2: Int = 1
"""Prefill knob bit 0: the the prefill read half selected attention visits each
token's selection in position order (`_msa_sort_selection`) in
`QSA_PF2_KEY_TILE`-key tiles. Off, it is the rank-order, 32-key-tile kernel."""
comptime QSA_PF_KNOB_V3: Int = 4
"""Prefill knob bit 2 (off: the `QSA_PF_KNOB_V2` path): the prefill read half
scores and selects with `qsa_score_select_prefill_body`."""
comptime QSA_PF_KNOB_V3_LONG: Int = 64
"""Prefill knob bit 6, with `QSA_PF_KNOB_V3`: the context is past the resident
`QSA_V3_PAGES` window, so P-a scores and selects with the streaming body and
attends over `QSA_V3_LONG_PAGES` bitmap words. Implies `QSA_PF_KNOB_GATEFUSE`."""
comptime QSA_PF_KNOB_S2B: Int = 8
"""Prefill knob bit 3 (off: the per-row head-epilogue stages): the prefill read
half runs the q/k prep, the indexer's query norm and rope and the index-key
store as one tile-major stage (`qsa_prefill_row_stage`)."""
comptime QSA_PF_KNOB_GATEFUSE: Int = 16
"""Prefill knob bit 4 (off: `qsa_gate_stage`): with `QSA_PF_KNOB_V3` the attention's epilogue
applies `sigmoid(gate)` and writes `gated` directly."""
comptime QSA_PF_KNOB_HC_PIPE: Int = 32
"""Prefill knob bit 5: both HC reads of the prefill launches (site A in the
prefill read half, site B in the prefill MoE half) run the software-pipelined
norm, silu and mix passes of `hc_read_prefill_body` (`pipe`."""
comptime QSA_PF_KNOB_STAMPS: Int = 2
"""Prefill knob bit 1: the prefill read half stores the shared UTIMER at its stage boundaries
into `QSA_PF_STAMP_BYTES` past the arena. No launcher sets it."""


@always_inline
def _pf_ncols(max_blocks: Int, knobs: Int) -> Int:
    """Score-matrix columns of a prefill arena: the V3 arms keep no matrix."""
    if (knobs & QSA_PF_KNOB_V3) != 0:
        return _SPARE_BLOCKS
    return max_blocks + _SPARE_BLOCKS


comptime QSA_PF2_KEY_TILE: Int = 128
"""Keys per selected-attention compute tile under `QSA_PF_KNOB_V2`."""
comptime QSA_PF_STAMP_BYTES: Int = 4096
comptime _PF_W_ENTRY: Int = 0
comptime _PF_W_HC: Int = 1
comptime _PF_W_PROJ: Int = 2
comptime _PF_W_IDXK: Int = 3
comptime _PF_W_COMPRESS: Int = 4
comptime _PF_W_SCORE: Int = 5
comptime _PF_W_SELECT: Int = 6
comptime _PF_W_ROPE: Int = 7
comptime _PF_W_ATTN: Int = 8
comptime _PF_W_GATE: Int = 9
comptime _PF_W_END: Int = 10
comptime _PF_W_MAGIC: Int = 11
comptime _PF_W_ATTN_CORE: Int = 16
"""Stamp words: 0-10 core 0 thread 0 (after each stage's global barrier, so a
difference is the stage's critical path; `_PF_W_SELECT` and `_PF_W_END` are
core 0's own ends), 11 the magic."""
comptime _PF_MAGIC: UInt64 = 0x51504632
comptime _AR_DTYPE = DType.float16

comptime PHASE_DECODE: Int = 0
comptime PHASE_PREFILL_A: Int = 1
comptime PHASE_PREFILL_B: Int = 2
comptime PHASE_PREFILL_C: Int = 3
comptime _P_A: Int = 1
comptime _P_MIX: Int = 2
comptime _P_TAIL: Int = 4
comptime _P_ALL: Int = 7
"""Parts of `_decode_body`: site A's read, the mixer through site A's write,
and site B's read, the MoE and site B's write."""
comptime _P_PROJ: Int = 8
comptime _P_OUT: Int = 16
"""The wide kernel splits the mixer: `_P_PROJ` the projections over all rows,
`_P_MIX` the head norms through the gate over all rows, `_P_OUT` `o_proj`,
the allreduce and site A's write over all rows."""


# ---------------------------------------------------------------------------
# Arena layouts.


struct QsaRegions:
    """The mixer's regions, from byte offset `start`, for `rows` rows; `end`
    is the first byte after them."""

    var qg: Int
    var kp: Int
    var vp: Int
    var qkv_k: Int
    var idx_qk: Int
    var idx_q: Int
    var idx_roped: Int
    var scores: Int
    var selection: Int
    var counts: Int
    var q_roped: Int
    var attn: Int
    var gated: Int
    var attn_out: Int
    var partials: Int
    var end: Int

    def __init__(
        out self,
        start: Int,
        rows: Int,
        hidden: Int,
        n_q: Int,
        head_dim: Int,
        idx_heads: Int,
        idx_dim: Int,
        ncols: Int,
        partial_rows: Int = 0,
        wide_rows: Int = 0,
    ):
        var s = Scratch()
        s.bytes = start
        # With `wide_rows` the projections' outputs, the gated rows and
        # `attn_out` hold every row plus the HMX stores' 32 padded rows, and
        # the mixer core's regions (`m`) every row: it runs once over them.
        var w = rows
        var m = rows
        var p_rows = partial_rows
        if wide_rows > 0:
            m = max(wide_rows, rows)
            w = m + 32
            p_rows = max(partial_rows, m)
        self.qg = s.take(w * 2 * n_q * head_dim, 2)
        self.kp = s.take(w * head_dim, 2)
        self.vp = s.take(w * head_dim, 2)
        self.qkv_k = s.take(m * (n_q + 2) * head_dim, 2)
        self.idx_qk = s.take(w * (idx_heads + 1) * idx_dim, 2)
        self.idx_q = s.take(m * idx_heads * idx_dim, 2)
        self.idx_roped = s.take(m * idx_heads * idx_dim, 2)
        self.scores = s.take(m * ncols, 4)
        self.selection = s.take(m * _WIDTH, 4)
        self.counts = s.take(m, 4)
        self.q_roped = s.take(m * n_q * head_dim, 2)
        # Decode's HVX attention gates into `gated` and never writes `attn`.
        self.attn = s.take(rows * n_q * head_dim, 2)
        self.gated = s.take(w * n_q * head_dim, 2)
        self.attn_out = s.take(w * hidden, 2)
        # Decode's HVX attention exchange; prefill passes no rows.
        self.partials = s.take(
            p_rows * qsa_attn_partial_row_floats(n_q, head_dim), 4
        )
        self.end = s.bytes


struct QsaDecodeScratch:
    """Decode arena for `rows_cap` (= the MoE row cap) rows: the MoE's
    `MoeLayerScratch` at offset 0 (`moe_half_body` finds it there), site A's
    `HcSiteScratch`, the mixer's regions, then site B's."""

    var total: Int
    var hc_a: Int
    var r: QsaRegions
    var mid_hs: Int
    var moe_out: Int
    var router_idx: Int
    var hc_b: Int
    var row_ids: Int
    var xa_all: Int
    var inject_a_all: Int
    var xb_all: Int
    var inject_b_all: Int

    def __init__(
        out self,
        rows_cap: Int,
        top_k: Int,
        hidden: Int,
        hc: Int,
        lowrank: Int,
        E: Int,
        moe_dim: Int,
        shared_dim: Int,
        n_q: Int,
        head_dim: Int,
        idx_heads: Int,
        idx_dim: Int,
        ncols: Int,
        shared_mxfp6: Bool = False,
        moe_impl1: Bool = False,
        all_rows: Int = 0,
        wide: Bool = False,
    ):
        self.hc_a = MoeLayerScratch(
            rows_cap,
            top_k,
            hidden,
            E,
            moe_dim,
            shared_dim,
            shared_mxfp6,
            moe_impl1,
            wide,
        ).total
        # Wide: the HMX HC read stores 32 padded rows.
        var hrows = max(rows_cap, 32) if wide else rows_cap
        var after_hc = HcSiteScratch(
            self.hc_a, hrows, hidden, hc, lowrank
        ).total
        self.r = QsaRegions(
            after_hc,
            rows_cap,
            hidden,
            n_q,
            head_dim,
            idx_heads,
            idx_dim,
            ncols,
            rows_cap,
            all_rows if wide else 0,
        )
        var s = Scratch()
        s.bytes = self.r.end
        # With `all_rows`, the regions the HC sites read and write over every
        # row of the launch are sized for all of them.
        var all = max(all_rows, rows_cap)
        self.mid_hs = s.take(all * hc * hidden, 2)
        self.moe_out = s.take(all * hidden, 2)
        self.router_idx = s.take(all * top_k, 4)
        self.hc_b = s.bytes
        s.bytes = HcSiteScratch(self.hc_b, hrows, hidden, hc, lowrank).total
        # A row group past the first reads its sequence rows from here, with
        # the closing entry at `[batch]`.
        self.row_ids = s.take(rows_cap + 1, 4)
        var extra = all if all_rows > rows_cap else 0
        # Wide: the HMX read's inject store writes whole 8-token blocks.
        var ipad = 8 if wide else 0
        self.xa_all = s.take(extra * hidden, 2)
        self.inject_a_all = s.take((extra + ipad) * hc, 2)
        self.xb_all = s.take(extra * hidden, 2)
        self.inject_b_all = s.take((extra + ipad) * hc, 2)
        self.total = s.bytes


struct QsaPrefillScratch:
    """Prefill arena for `rows_cap` rows (a power-of-two row class): site A's
    `HcSiteScratch` at 0 (site B reuses it once site A's write has run), the
    mixer's regions, the two allreduce destinations."""

    var total: Int
    var r: QsaRegions
    var ar_out: Int
    var mid_hs: Int
    var moe_out: Int
    var moe_ar: Int
    var moe_arena: Int
    var b_scratch: Int

    def __init__(
        out self,
        rows_cap: Int,
        top_k: Int,
        hidden: Int,
        hc: Int,
        lowrank: Int,
        E: Int,
        moe_dim: Int,
        shared_dim: Int,
        n_q: Int,
        head_dim: Int,
        idx_heads: Int,
        idx_dim: Int,
        ncols: Int,
        b_scratch_bytes: Int,
    ):
        var after_hc = HcSiteScratch(0, rows_cap, hidden, hc, lowrank).total
        self.r = QsaRegions(
            after_hc,
            rows_cap,
            hidden,
            n_q,
            head_dim,
            idx_heads,
            idx_dim,
            ncols,
        )
        var s = Scratch()
        s.bytes = self.r.end
        self.ar_out = s.take(rows_cap * hidden, 2)
        self.mid_hs = s.take(rows_cap * hc * hidden, 2)
        self.moe_out = s.take(rows_cap * hidden, 2)
        self.moe_ar = s.take(rows_cap * hidden, 2)
        self.moe_arena = s.take(
            qwen4_exp_moe_prefill_bytes(
                E, top_k, hidden, moe_dim, shared_dim, rows_cap
            ),
            1,
        )
        self.b_scratch = s.take(b_scratch_bytes, 1)
        self.total = s.bytes


def _prefill_b_scratch_bytes(
    rows_cap: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    n_q: Int,
    head_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
) -> Int:
    """The most any GEMM here croutonizes into: the four projections, `o_proj`
    and the two hyper-connection shapes."""
    return max(
        max(
            max(
                max_b_scratch_bytes(rows_cap, hidden, 2 * n_q * head_dim),
                max_b_scratch_bytes(rows_cap, hidden, head_dim),
            ),
            max(
                max_b_scratch_bytes(
                    rows_cap, hidden, (idx_heads + 1) * idx_dim
                ),
                max_b_scratch_bytes(rows_cap, n_q * head_dim, hidden),
            ),
        ),
        hc_prefill_b_scratch_bytes(rows_cap, hidden, hc, lowrank),
    )


# ---------------------------------------------------------------------------
# Operands.


struct QsaArgs:
    """Every pointer and Int of the layer kernels, so the decode and prefill
    kernels share one body. A `*_bias` is the byte offset a windowed view's
    pointer sits past the view's start (0 when whole); it is taken back off."""

    var out_hs: Int
    var hs: Int
    var arena: Int
    var hc_norm: Int
    var hc_down: Int
    var hc_up: Int
    var hc_inject: Int
    var wq: Int
    var wk: Int
    var wv: Int
    var q_norm: Int
    var k_norm: Int
    var freqs: Int
    var idx_qk_w: Int
    var idx_q_norm: Int
    var idx_k_norm: Int
    var idx_rotary: Int
    var o_proj: Int
    var kv_blocks: Int
    var cache_lengths: Int
    var kv_lut: Int
    var idx_blocks: Int
    var idx_lut: Int
    var idx_cache_lengths: Int
    var row_offsets: Int
    var positions: Int
    var key_counts: Int
    var pooled_keys: Int
    var pool_rows: Int
    var mb_norm: Int
    var mb_down: Int
    var mb_up: Int
    var mb_inject: Int
    var router_w: Int
    var sh_gate: Int
    var sh_up: Int
    var sh_down: Int
    var sh_scale: Int
    var w_gate_up: Int
    var w_down_e: Int
    var sh_gate_up: Int
    var next_hca_down: Int
    var rope_base: Int
    var idx_scales: Int
    var hidden: Int
    var hc: Int
    var lowrank: Int
    var E: Int
    var moe_dim: Int
    var shared_dim: Int
    var n_ranks: Int
    var tokens: Int
    var batch: Int
    var max_blocks: Int
    var page_size: Int
    var lut_stride: Int
    var num_layers: Int
    var idx_page_size: Int
    var idx_lut_stride: Int
    var idx_layers: Int
    var layer_idx: Int
    var rows_cap: Int
    var b_scratch_bytes: Int
    var hca_flags: Int
    var pool_stride: Int
    var data: Int
    var tcm: Int
    var signals: Int
    var idx_i8: Int
    """1 when `idx_blocks` holds int8 codes and `idx_scales` their scales."""
    var kv_elems: Int
    var idx_bytes: Int
    var scales_elems: Int
    var pool_elems: Int

    def __init__(
        out self,
        out_hs: F16Ptr,
        hs: F16Ptr,
        arena: U8Ptr,
        hc_norm: F16Ptr,
        hc_down: F16Ptr,
        hc_up: F16Ptr,
        hc_inject: F16Ptr,
        wq: F16Ptr,
        wk: F16Ptr,
        wv: F16Ptr,
        q_norm: F16Ptr,
        k_norm: F16Ptr,
        freqs: F16Ptr,
        idx_qk_w: F16Ptr,
        idx_q_norm: F16Ptr,
        idx_k_norm: F16Ptr,
        idx_rotary: F16Ptr,
        o_proj: F16Ptr,
        kv_blocks: F16Ptr,
        cache_lengths: U32Ptr,
        kv_lut: U32Ptr,
        idx_blocks: F16Ptr,
        idx_lut: U32Ptr,
        idx_cache_lengths: U32Ptr,
        row_offsets: U32Ptr,
        positions: I32Ptr,
        key_counts: I32Ptr,
        pooled_keys: F16Ptr,
        pool_rows: U32Ptr,
        mb_norm: F16Ptr,
        mb_down: F16Ptr,
        mb_up: F16Ptr,
        mb_inject: F16Ptr,
        router_w: F16Ptr,
        sh_gate: F16Ptr,
        sh_up: F16Ptr,
        sh_down: F16Ptr,
        sh_scale: F16Ptr,
        w_gate_up: U8Ptr,
        w_down_e: U8Ptr,
        sh_gate_up: U8Ptr,
        next_hca_down: F16Ptr,
        rope_base: I32Ptr,
        idx_scales: F16Ptr,
        hidden: Int,
        hc: Int,
        lowrank: Int,
        E: Int,
        moe_dim: Int,
        shared_dim: Int,
        n_ranks: Int,
        tokens: Int,
        batch: Int,
        max_blocks: Int,
        page_size: Int,
        lut_stride: Int,
        num_layers: Int,
        idx_page_size: Int,
        idx_lut_stride: Int,
        idx_layers: Int,
        layer_idx: Int,
        rows_cap: Int,
        b_scratch_bytes: Int,
        hca_flags: Int,
        pool_stride: Int,
        data: U8Ptr,
        tcm: U8Ptr,
        signals: U32Ptr,
        idx_i8: Int = 0,
        kv_bias: Int = 0,
        idx_bias: Int = 0,
        scales_bias: Int = 0,
        pool_bias: Int = 0,
        kv_elems: Int = 0,
        idx_bytes: Int = 0,
        scales_elems: Int = 0,
        pool_elems: Int = 0,
    ):
        self.out_hs = Int(out_hs)
        self.hs = Int(hs)
        self.arena = Int(arena)
        self.hc_norm = Int(hc_norm)
        self.hc_down = Int(hc_down)
        self.hc_up = Int(hc_up)
        self.hc_inject = Int(hc_inject)
        self.wq = Int(wq)
        self.wk = Int(wk)
        self.wv = Int(wv)
        self.q_norm = Int(q_norm)
        self.k_norm = Int(k_norm)
        self.freqs = Int(freqs)
        self.idx_qk_w = Int(idx_qk_w)
        self.idx_q_norm = Int(idx_q_norm)
        self.idx_k_norm = Int(idx_k_norm)
        self.idx_rotary = Int(idx_rotary)
        self.o_proj = Int(o_proj)
        self.kv_blocks = Int(kv_blocks) - kv_bias
        self.cache_lengths = Int(cache_lengths)
        self.kv_lut = Int(kv_lut)
        self.idx_blocks = Int(idx_blocks) - idx_bias
        self.idx_lut = Int(idx_lut)
        self.idx_cache_lengths = Int(idx_cache_lengths)
        self.row_offsets = Int(row_offsets)
        self.positions = Int(positions)
        self.key_counts = Int(key_counts)
        self.pooled_keys = Int(pooled_keys) - pool_bias
        self.pool_rows = Int(pool_rows)
        self.mb_norm = Int(mb_norm)
        self.mb_down = Int(mb_down)
        self.mb_up = Int(mb_up)
        self.mb_inject = Int(mb_inject)
        self.router_w = Int(router_w)
        self.sh_gate = Int(sh_gate)
        self.sh_up = Int(sh_up)
        self.sh_down = Int(sh_down)
        self.sh_scale = Int(sh_scale)
        self.w_gate_up = Int(w_gate_up)
        self.w_down_e = Int(w_down_e)
        self.sh_gate_up = Int(sh_gate_up)
        self.next_hca_down = Int(next_hca_down)
        self.rope_base = Int(rope_base)
        self.idx_scales = Int(idx_scales) - scales_bias
        self.hidden = hidden
        self.hc = hc
        self.lowrank = lowrank
        self.E = E
        self.moe_dim = moe_dim
        self.shared_dim = shared_dim
        self.n_ranks = n_ranks
        self.tokens = tokens
        self.batch = batch
        self.max_blocks = max_blocks
        self.page_size = page_size
        self.lut_stride = lut_stride
        self.num_layers = num_layers
        self.idx_page_size = idx_page_size
        self.idx_lut_stride = idx_lut_stride
        self.idx_layers = idx_layers
        self.layer_idx = layer_idx
        self.rows_cap = rows_cap
        self.b_scratch_bytes = b_scratch_bytes
        self.hca_flags = hca_flags
        self.pool_stride = pool_stride
        self.data = Int(data)
        self.tcm = Int(tcm)
        self.signals = Int(signals)
        self.idx_i8 = idx_i8
        self.kv_elems = kv_elems
        self.idx_bytes = idx_bytes
        self.scales_elems = scales_elems
        self.pool_elems = pool_elems


@inline(.never)
def _attention_stage[
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
    KV_I8: Bool = False,
    kv_deferred: Bool = False,
](
    q: F16Ptr,
    kv_blocks: F16Ptr,
    output: F16Ptr,
    row_offsets: U32Ptr,
    lut: U32Ptr,
    selection: I32Ptr,
    counts: I32Ptr,
    tokens: Int,
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    batch: Int,
    scale: Float32,
    page_size: Int,
    pf2: Bool = False,
    pf3: Bool = False,
    cache_lengths: U32Ptr = U32Ptr.unsafe_dangling(),
    sel_bits: U32Ptr = U32Ptr.unsafe_dangling(),
    gate_fused: Bool = False,
    gate_proj: F16Ptr = F16Ptr.unsafe_dangling(),
    pf3l: Bool = False,
    kv_elems: Int = 0,
):
    """`attention.qsa.ragged.paged`'s body: a prefill launch's item partition.
    With `KV_I8` the cache is int8 codes with their fp16 scales in the row.
    With `kv_deferred`, `kv_blocks` is the pool's handle (`kv_elems` 64-element
    units).
    """
    comptime assert (
        not KV_I8 or head_dim % 128 == 0
    ), "int8 KV needs head_dim % 128"
    comptime assert not (kv_deferred and KV_I8), "deferred KV is fp16 only"
    if not participates[Int(FA_THREAD_MASK_SB)](UInt32(npu_thread_idx())):
        return
    debug_assert(
        Int(output) % HVX_VECTOR_SIZE == 0,
        "qsa layer op: attention output must be HVX aligned",
    )
    debug_assert(
        Int(q) % HVX_VECTOR_SIZE == 0,
        "qsa layer op: attention q must be HVX aligned",
    )
    var q_p = ImmPointer[Float16, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(q)
    )
    comptime kv_dtype = DType.int8 if KV_I8 else DType.float16
    var kv_p = ImmPointer[Scalar[kv_dtype], ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(kv_blocks)
    )
    var kv_buf = deferred_pool[kv_dtype](
        Pointer[Scalar[kv_dtype], MutUnsafeAnyOrigin](
            unsafe_from_address=Int(kv_blocks)
        ),
        kv_elems if kv_deferred else 0,
    )
    var out_p = MutPointer[Float16, MutUnsafeUntrackedOrigin](
        unsafe_from_address=Int(output)
    )
    var offs_p = ImmPointer[UInt32, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(row_offsets)
    )
    var lut_p = ImmPointer[UInt32, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(lut)
    )
    var sel_p = ImmPointer[Int32, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(selection)
    )
    var cnt_p = ImmPointer[Int32, ImmUnsafeUntrackedOrigin](
        unsafe_from_address=Int(counts)
    )
    if pf3:
        var cl_p = ImmPointer[UInt32, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(cache_lengths)
        )
        var sb_p = ImmPointer[UInt32, ImmUnsafeUntrackedOrigin](
            unsafe_from_address=Int(sel_bits)
        )
        if pf3l:
            _qsa_msa_dense_body[
                num_cores,
                n_q,
                1,
                head_dim,
                QSA_V3_LONG_PAGES,
                True,
                True,
                kv_dtype=kv_dtype,
                deferred_kv=kv_deferred,
                kv_map_budget_bytes=QSA_KV_MAP_BUDGET,
            ](
                q_p,
                kv_p,
                out_p,
                offs_p,
                cl_p,
                lut_p,
                sb_p,
                tokens,
                lut_stride,
                num_layers,
                UInt32(layer_idx),
                batch,
                scale,
                ImmPointer[Float16, ImmUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(gate_proj)
                ),
                kv_deferred=kv_buf,
            )
            return
        if gate_fused:
            _qsa_msa_dense_body[
                num_cores,
                n_q,
                1,
                head_dim,
                QSA_V3_PAGES,
                True,
                True,
                kv_dtype=kv_dtype,
                deferred_kv=kv_deferred,
                kv_map_budget_bytes=QSA_KV_MAP_BUDGET,
            ](
                q_p,
                kv_p,
                out_p,
                offs_p,
                cl_p,
                lut_p,
                sb_p,
                tokens,
                lut_stride,
                num_layers,
                UInt32(layer_idx),
                batch,
                scale,
                ImmPointer[Float16, ImmUnsafeUntrackedOrigin](
                    unsafe_from_address=Int(gate_proj)
                ),
                kv_deferred=kv_buf,
            )
        else:
            _qsa_msa_dense_body[
                num_cores,
                n_q,
                1,
                head_dim,
                QSA_V3_PAGES,
                True,
                kv_dtype=kv_dtype,
                deferred_kv=kv_deferred,
                kv_map_budget_bytes=QSA_KV_MAP_BUDGET,
            ](
                q_p,
                kv_p,
                out_p,
                offs_p,
                cl_p,
                lut_p,
                sb_p,
                tokens,
                lut_stride,
                num_layers,
                UInt32(layer_idx),
                batch,
                scale,
                kv_deferred=kv_buf,
            )
        return
    if pf2:
        _msa_selected_body[
            num_cores,
            n_q,
            1,
            head_dim,
            _WIDTH,
            0,
            0,
            sort_selection=True,
            key_tile=QSA_PF2_KEY_TILE,
            kv_dtype=kv_dtype,
            deferred_kv=kv_deferred,
            kv_map_budget_bytes=QSA_KV_MAP_BUDGET,
        ](
            q_p,
            kv_p,
            out_p,
            offs_p,
            lut_p,
            sel_p,
            cnt_p,
            tokens,
            lut_stride,
            num_layers,
            UInt32(layer_idx),
            batch,
            scale,
            _WIDTH,
            page_size,
            kv_buf,
        )
        return
    _msa_selected_body[
        num_cores,
        n_q,
        1,
        head_dim,
        _WIDTH,
        0,
        0,
        sort_selection=QSA_PREFILL_SORT_SELECTION,
        kv_dtype=kv_dtype,
        deferred_kv=kv_deferred,
        kv_map_budget_bytes=QSA_KV_MAP_BUDGET,
    ](
        q_p,
        kv_p,
        out_p,
        offs_p,
        lut_p,
        sel_p,
        cnt_p,
        tokens,
        lut_stride,
        num_layers,
        UInt32(layer_idx),
        batch,
        scale,
        _WIDTH,
        page_size,
        kv_buf,
    )


@always_inline
def _pf_put(at: Int, word: Int, value: UInt64):
    """One stamp word into the DDR region at `at`, drained before the thread
    moves on (the host reads it after the launch)."""
    var words = Pointer[UInt64, MutUnsafeAnyOrigin](unsafe_from_address=at)
    words.unsafe_offset(word)[] = value
    _syncht()


@always_inline
def _pf_stamp(at: Int, word: Int):
    """`QSA_PF_KNOB_STAMPS`: core 0 thread 0 stores the shared UTIMER (the
    clock every core reads alike) into stamp word `word`; nothing when `at`
    is 0, so the default prefill launch stores nothing."""
    if at != 0 and Int(npu_core_idx()) == 0 and Int(npu_thread_idx()) == 0:
        _pf_put(at, word, _read_utimer())


@always_inline
def _pf_stamp_core(at: Int, word: Int):
    """As `_pf_stamp`, by thread 0 of every core, into word `word + core`."""
    if at != 0 and Int(npu_thread_idx()) == 0:
        _pf_put(at, word + Int(npu_core_idx()), _read_utimer())


def _pf_stamp_offset(scratch_total: Int) -> Int:
    """Byte offset of the stamp region past a prefill arena of
    `scratch_total` bytes (the last scratch region need not end aligned)."""
    return (scratch_total + 127) // 128 * 128


# ---------------------------------------------------------------------------
# Stages.


def _dbg_dump_i32(
    src: I32Ptr, width: Int, rows: Int, out_hs: F16Ptr, stream: Int
):
    """Debug only: copies `src [rows, width]` int32 into the first `width`
    columns of each `out_hs` row (`stream` wide) reinterpreted as int32 --
    the host reads the buffer as int32 for these dumps."""
    global_barrier[_LAYER_CORES]()
    if Int(npu_core_idx()) == 0 and Int(npu_thread_idx()) == 0:
        for t in range(rows):
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    src.unsafe_offset(t * width).unsafe_bitcast[UInt8](),
                    width * 4,
                    out_hs.unsafe_offset(t * stream).unsafe_bitcast[UInt8](),
                    0,
                )
            )


@always_inline
def _f16(addr: Int) -> F16Ptr:
    return F16Ptr(unsafe_from_address=addr)


@always_inline
def _u8(addr: Int) -> U8Ptr:
    return U8Ptr(unsafe_from_address=addr)


@always_inline
def _u32(addr: Int) -> U32Ptr:
    return U32Ptr(unsafe_from_address=addr)


@always_inline
def _i32(addr: Int) -> I32Ptr:
    return I32Ptr(unsafe_from_address=addr)


@always_inline
def _i8(addr: Int) -> I8Ptr:
    return I8Ptr(unsafe_from_address=addr)


comptime _dbg_stage[ar_stage: Int]: Int = (
    ar_stage if (
        ar_stage == 3
        or ar_stage == 4
        or ar_stage == 6
        or ar_stage == 7
        or ar_stage == 8
    ) else 0
)
"""The mixer stage a debug `ar_stage` stops at (3 attention output, 4 gated,
6 `x`, 7 roped q, 8 selection+counts), else 0."""


@always_inline
def _dbg_dump(src: F16Ptr, width: Int, rows: Int, out_hs: F16Ptr, stream: Int):
    """Debug only: copies `src [rows, width]` into the first `width` columns
    of each `out_hs` row (`stream` wide), after a global barrier."""
    global_barrier[_LAYER_CORES]()
    if Int(npu_core_idx()) == 0 and Int(npu_thread_idx()) == 0:
        for t in range(rows):
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    src.unsafe_offset(t * width).unsafe_bitcast[UInt8](),
                    width * 2,
                    out_hs.unsafe_offset(t * stream).unsafe_bitcast[UInt8](),
                    0,
                )
            )


@inline(.never)
def _o_proj_hvx[
    num_cores: Int
](c: F16Ptr, a: F16Ptr, w: U8Ptr, rows: Int, K: Int, N: Int):
    """`o_proj` over all rows of a wide launch on the GEMV arm (up to 8 rows),
    kept out of line so no HVX code is scheduled beside the HMX stages."""
    var o0 = 0
    while o0 < rows:
        var on = min(HVX_GROUP_ROWS, rows - o0)
        _stage_x[HVX_GROUP_ROWS](a.unsafe_offset(o0 * K), on, K)
        gdn_gemv_mxfp8_prestaged[num_cores, HVX_GROUP_ROWS](
            c.unsafe_offset(o0 * N),
            w,
            N,
            c.unsafe_offset(o0 * N),
            w,
            0,
            _x_slot(),
            on,
            K,
        )
        core_barrier()
        o0 += on


@always_inline
def _qsa_mixer[
    PREFILL: Bool,
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
    rotary_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    idx_rotary: Int,
    ratio: Int,
    MR: Int,
    norm_eps: Float32,
    idx_eps: Float32,
    scale: Float32,
    score_scale: Float32,
    DBG: Int,
    dense_mx: Bool = False,
    KV_I8: Bool = False,
    wide: Bool = False,
    kv_deferred: Bool = False,
](
    a: QsaArgs,
    r: QsaRegions,
    x: F16Ptr,
    b_scratch: U8Ptr,
    pf2: Bool = False,
    pf_stamp: Int = 0,
    pf3: Bool = False,
    pf_gate: Bool = False,
    pf_rows: Bool = False,
    pf3l: Bool = False,
    mix_part: Int = 0,
    row0: Int = 0,
):
    """Projections through `o_proj` into `r.attn_out` (this rank's partial)
    after site A's read. `wide` runs one `mix_part` per call: `_P_PROJ`,
    `_P_MIX` (rows from `row0`) or `_P_OUT`."""
    comptime Q = n_q * head_dim
    comptime QG = 2 * Q
    comptime IDX_ROW = (idx_heads + 1) * idx_dim
    # Global barriers separate the stages, and each releases its maps before
    # it ends, so one core holds at most the largest stage's granules.
    comptime assert not kv_deferred or (
        max(
            QSA_KV_MAP_GRANULES,
            max(
                qsa_compress_map_granules[POOL_DEFERRED=True](),
                QSA_STORE_MAP_GRANULES,
            ),
        )
        <= KV_MAP_GRANULE_BUDGET
    ), "QSA layer: a stage exceeds the core's granule budget"
    var rows = a.tokens
    var ncols = a.max_blocks + _SPARE_BLOCKS
    var arena = _u8(a.arena)
    var qg = region[Float16](arena, r.qg)
    var kp = region[Float16](arena, r.kp)
    var vp = region[Float16](arena, r.vp)
    var qkv_k = region[Float16](arena, r.qkv_k)
    var idx_qk = region[Float16](arena, r.idx_qk)
    var idx_q = region[Float16](arena, r.idx_q)
    var idx_roped = region[Float16](arena, r.idx_roped)
    var scores = region[Float32](arena, r.scores)
    var selection = region[Int32](arena, r.selection)
    var counts = region[Int32](arena, r.counts)
    var q_roped = region[Float16](arena, r.q_roped)
    var attn = region[Float16](arena, r.attn)
    var gated = region[Float16](arena, r.gated)
    var attn_out = region[Float16](arena, r.attn_out)
    comptime if wide:
        # The group's rows of the all-row regions (`row0` is 0 for the
        # projections and `o_proj`, which take every row).
        qg = qg.unsafe_offset(row0 * QG)
        kp = kp.unsafe_offset(row0 * head_dim)
        vp = vp.unsafe_offset(row0 * head_dim)
        idx_qk = idx_qk.unsafe_offset(row0 * IDX_ROW)
        gated = gated.unsafe_offset(row0 * Q)
    var stream = a.hc * a.hidden

    comptime if DBG == 6:
        _dbg_dump(x, a.hidden, rows, _f16(a.out_hs), stream)
        return
    # Projections on `x`, one region each.
    comptime if PREFILL and dense_mx:
        # One-A multi-B: `x` packed once per row tile for all four.
        matmul_hmx_multi_stage[num_cores](
            MultiSegs(
                _u8(a.wq),
                qg.unsafe_bitcast[UInt8](),
                QG,
                1,
                _u8(a.wk),
                kp.unsafe_bitcast[UInt8](),
                head_dim,
                1,
                _u8(a.wv),
                vp.unsafe_bitcast[UInt8](),
                head_dim,
                1,
                _u8(a.idx_qk_w),
                idx_qk.unsafe_bitcast[UInt8](),
                IDX_ROW,
                1,
            ),
            x.unsafe_bitcast[UInt8](),
            rows,
            a.hidden,
        )
    elif PREFILL:
        gemm_fp16_stage[num_cores](
            qg, x, _f16(a.wq), b_scratch, rows, a.hidden, QG
        )
        global_barrier[num_cores]()
        gemm_fp16_stage[num_cores](
            kp, x, _f16(a.wk), b_scratch, rows, a.hidden, head_dim
        )
        global_barrier[num_cores]()
        gemm_fp16_stage[num_cores](
            vp, x, _f16(a.wv), b_scratch, rows, a.hidden, head_dim
        )
        global_barrier[num_cores]()
        gemm_fp16_stage[num_cores](
            idx_qk, x, _f16(a.idx_qk_w), b_scratch, rows, a.hidden, IDX_ROW
        )
    elif wide:
        if (mix_part & _P_PROJ) != 0:
            # The wide kernel runs past one row group, above the crossover:
            # the HMX arm only. `x` is whole in DDR (site A's barrier).
            debug_assert(
                dense_arm(STAGE_QSA_PROJ, rows) == ARM_HMX,
                "the wide QSA kernel's projections take the HMX arm",
            )
            decode_hmx_qsa_proj[num_cores](
                qg,
                kp,
                vp,
                idx_qk,
                x,
                _u8(a.wq),
                _u8(a.wk),
                _u8(a.wv),
                _u8(a.idx_qk_w),
                rows,
                a.hidden,
                QG,
                head_dim,
                head_dim,
                IDX_ROW,
            )
            glm53_stamp(ST_QL_GEMV_Q)
            glm53_stamp(ST_QL_GEMV_K)
            glm53_stamp(ST_QL_GEMV_V)
            glm53_stamp(ST_QL_GEMV_INDEX)
    elif dense_mx:
        # the prestaged-A path for QSA: `x` staged once into `X_SLOT`; q|gate
        # with k and v with the indexer rows are two dual prestaged-A calls
        # whose row-tiles are dealt over every core and thread.
        _stage_x[MR](x, rows, a.hidden)
        var xs = _x_slot()
        gdn_gemv_mxfp8_prestaged[num_cores, MR](
            qg, _u8(a.wq), QG, kp, _u8(a.wk), head_dim, xs, rows, a.hidden
        )
        glm53_stamp(ST_QL_GEMV_Q)
        glm53_stamp(ST_QL_GEMV_K)
        gdn_gemv_mxfp8_prestaged[num_cores, MR](
            vp,
            _u8(a.wv),
            head_dim,
            idx_qk,
            _u8(a.idx_qk_w),
            IDX_ROW,
            xs,
            rows,
            a.hidden,
        )
        glm53_stamp(ST_QL_GEMV_V)
        glm53_stamp(ST_QL_GEMV_INDEX)
    else:
        # `x` staged once into this core's `X_SLOT`; the four GEMVs read it
        # there, so no barrier between them. The slot is dead after the
        # global barrier below (no slot outlives a QSA layer's attention).
        _stage_x[MR](x, rows, a.hidden)
        var xs = _x_slot()
        _gemv_rows_prestaged[num_cores, MR](
            qg, xs, _f16(a.wq), rows, a.hidden, QG
        )
        glm53_stamp(ST_QL_GEMV_Q)
        _gemv_rows_prestaged[num_cores, MR](
            kp, xs, _f16(a.wk), rows, a.hidden, head_dim
        )
        glm53_stamp(ST_QL_GEMV_K)
        _gemv_rows_prestaged[num_cores, MR](
            vp, xs, _f16(a.wv), rows, a.hidden, head_dim
        )
        glm53_stamp(ST_QL_GEMV_V)
        _gemv_rows_prestaged[num_cores, MR](
            idx_qk, xs, _f16(a.idx_qk_w), rows, a.hidden, IDX_ROW
        )
        glm53_stamp(ST_QL_GEMV_INDEX)
    comptime if wide:
        if (mix_part & _P_PROJ) != 0:
            global_barrier[num_cores]()
            glm53_stamp(ST_QL_BAR_PROJ)
    else:
        global_barrier[num_cores]()
        glm53_stamp(ST_QL_BAR_PROJ)
    comptime if PREFILL:
        _pf_stamp(pf_stamp, _PF_W_PROJ)
    else:
        prefetch_code_more(0)
    comptime if wide:
        if (mix_part & _P_MIX) == 0:
            if (mix_part & _P_OUT) != 0:
                # `gated` is whole in DDR (`_P_MIX`'s closing barrier); the
                # HMX arm reads it there.
                if dense_arm(STAGE_OUT_PROJ, rows) == ARM_HMX:
                    decode_hmx_mx8[num_cores](
                        attn_out, gated, _u8(a.o_proj), rows, Q, a.hidden
                    )
                else:
                    _o_proj_hvx[num_cores](
                        attn_out, gated, _u8(a.o_proj), rows, Q, a.hidden
                    )
                glm53_stamp(ST_QL_GEMV_O)
            return
    # q/k head norms with the lane permute; the indexer's query norm, then the
    # indexer's query rope.
    var run_s2b = False
    comptime if PREFILL:
        run_s2b = pf_rows
    if run_s2b:
        comptime if PREFILL:
            qsa_prefill_row_stage[
                num_cores,
                n_q,
                head_dim,
                rotary_dim // 2,
                (head_dim - rotary_dim) // 2,
                idx_heads,
                idx_dim,
                idx_rotary,
                norm_eps,
                kv_deferred,
            ](
                qg,
                kp,
                vp,
                qkv_k,
                idx_qk,
                idx_roped,
                _f16(a.q_norm),
                _f16(a.k_norm),
                _f16(a.idx_q_norm),
                _f16(a.idx_rotary),
                _i32(a.positions),
                _f16(a.idx_blocks),
                _u32(a.idx_lut),
                _u32(a.row_offsets),
                _u32(a.idx_cache_lengths),
                a.batch,
                rows,
                IDX_ROW,
                a.idx_page_size,
                a.idx_lut_stride,
                a.idx_layers,
                a.layer_idx,
                _i32(a.rope_base),
                _f16(a.idx_scales),
                a.idx_i8 != 0,
                a.idx_bytes,
                a.scales_elems,
            )
        glm53_stamp(ST_QL_INDEX_ROPE_STORE)
    else:
        var index_fast = qsa_index_fast(rows, a.batch)
        if index_fast:
            # The DMA thread (idle in the q/k prep and the index norm)
            # fills the position-only operands of the index rope and key
            # store; the core barrier below publishes them.
            qsa_index_prefetch_stage[idx_rotary](
                _i32(a.positions),
                _f16(a.idx_rotary),
                _u32(a.row_offsets),
                _u32(a.idx_cache_lengths),
                _u32(a.idx_lut),
                rows,
                a.batch,
                a.idx_page_size,
                a.idx_lut_stride,
                _i32(a.rope_base),
            )
        qsa_qk_prep_stage[
            num_cores,
            n_q,
            head_dim,
            rotary_dim // 2,
            (head_dim - rotary_dim) // 2,
            norm_eps,
        ](qg, kp, vp, qkv_k, _f16(a.q_norm), _f16(a.k_norm), rows)
        glm53_stamp(ST_QL_QK_PREP)
        qsa_index_q_norm_stage[
            num_cores, idx_heads, idx_dim, IDX_ROW, norm_eps
        ](idx_qk, idx_q, _f16(a.idx_q_norm), rows)
        glm53_stamp(ST_QL_INDEX_Q_NORM)
        if index_fast:
            core_barrier()
            glm53_stamp(ST_QL_INDEX_ROPE)
            qsa_index_rope_store_stage[
                num_cores, idx_heads, idx_dim, idx_rotary, kv_deferred
            ](
                idx_q,
                idx_roped,
                idx_qk,
                idx_heads * idx_dim,
                IDX_ROW,
                _f16(a.idx_blocks),
                rows,
                a.batch,
                a.idx_page_size,
                a.idx_layers,
                a.layer_idx,
                _f16(a.idx_scales),
                a.idx_i8 != 0,
                a.idx_bytes,
                a.scales_elems,
            )
        else:
            qsa_index_rope_stage[num_cores, idx_heads, idx_dim, idx_rotary](
                idx_q,
                idx_roped,
                _f16(a.idx_rotary),
                _i32(a.positions),
                rows,
                _u32(a.row_offsets),
                a.batch,
                _i32(a.rope_base),
            )
            glm53_stamp(ST_QL_INDEX_ROPE)
            # Indexer: the raw-key store, then compression and score.
            core_barrier()
            if a.idx_i8 != 0:
                qsa_store_index_key_i8_stage[num_cores, idx_dim, kv_deferred](
                    idx_qk,
                    idx_heads * idx_dim,
                    IDX_ROW,
                    _i8(a.idx_blocks),
                    _f16(a.idx_scales),
                    _u32(a.idx_lut),
                    _u32(a.row_offsets),
                    _u32(a.idx_cache_lengths),
                    a.batch,
                    rows,
                    a.idx_page_size,
                    a.idx_lut_stride,
                    a.idx_layers,
                    a.layer_idx,
                    a.idx_bytes,
                    a.scales_elems,
                )
            else:
                qsa_store_index_key_stage[num_cores, idx_dim, kv_deferred](
                    idx_qk,
                    idx_heads * idx_dim,
                    IDX_ROW,
                    _f16(a.idx_blocks),
                    _u32(a.idx_lut),
                    _u32(a.row_offsets),
                    _u32(a.idx_cache_lengths),
                    a.batch,
                    rows,
                    a.idx_page_size,
                    a.idx_lut_stride,
                    a.idx_layers,
                    a.layer_idx,
                    a.idx_bytes,
                )
        glm53_stamp(ST_QL_INDEX_ROPE_STORE)
    global_barrier[num_cores]()
    glm53_stamp(ST_QL_BAR_IDXK)
    comptime if PREFILL:
        _pf_stamp(pf_stamp, _PF_W_IDXK)
    # Only the blocks this forward completes are compressed (from
    # `cache_lengths // ratio`); the pool row holds the earlier ones.
    comptime if kv_deferred:
        if a.idx_i8 != 0:
            qsa_compress_keys_pool_npu[
                DType.float16,
                DType.float16,
                idx_dim,
                idx_rotary,
                ratio,
                num_cores,
                True,
                True,
                DType.int8,
                POOL_DEFERRED=True,
            ](
                _f16(a.pooled_keys),
                _u32(a.pool_rows),
                _f16(a.idx_k_norm),
                _f16(a.idx_rotary),
                _i32(a.key_counts),
                _u32(a.idx_cache_lengths),
                deferred_pool[DType.int8](_i8(a.idx_blocks), a.idx_bytes),
                _u32(a.idx_lut),
                a.batch,
                a.max_blocks,
                a.pool_stride,
                a.idx_page_size,
                a.idx_lut_stride,
                a.idx_layers,
                a.layer_idx,
                idx_eps,
                _i32(a.rope_base),
                deferred_pool[DType.float16](
                    _f16(a.idx_scales), a.scales_elems
                ),
                True,
                a.pool_elems,
            )
        else:
            qsa_compress_keys_pool_npu[
                DType.float16,
                DType.float16,
                idx_dim,
                idx_rotary,
                ratio,
                num_cores,
                True,
                True,
                DType.float16,
                POOL_DEFERRED=True,
            ](
                _f16(a.pooled_keys),
                _u32(a.pool_rows),
                _f16(a.idx_k_norm),
                _f16(a.idx_rotary),
                _i32(a.key_counts),
                _u32(a.idx_cache_lengths),
                deferred_pool_bytes[DType.float16](
                    _f16(a.idx_blocks), a.idx_bytes
                ),
                _u32(a.idx_lut),
                a.batch,
                a.max_blocks,
                a.pool_stride,
                a.idx_page_size,
                a.idx_lut_stride,
                a.idx_layers,
                a.layer_idx,
                idx_eps,
                _i32(a.rope_base),
                deferred_pool[DType.float16](
                    _f16(a.idx_scales), a.scales_elems
                ),
                False,
                a.pool_elems,
            )
    else:
        qsa_compress_keys_pool_npu[
            DType.float16,
            DType.float16,
            idx_dim,
            idx_rotary,
            ratio,
            num_cores,
            True,
        ](
            _f16(a.pooled_keys),
            _u32(a.pool_rows),
            _f16(a.idx_k_norm),
            _f16(a.idx_rotary),
            _i32(a.key_counts),
            _u32(a.idx_cache_lengths),
            _f16(a.idx_blocks),
            _u32(a.idx_lut),
            a.batch,
            a.max_blocks,
            a.pool_stride,
            a.idx_page_size,
            a.idx_lut_stride,
            a.idx_layers,
            a.layer_idx,
            idx_eps,
            _i32(a.rope_base),
            _f16(a.idx_scales),
            a.idx_i8 != 0,
        )
    glm53_stamp(ST_QL_COMPRESS_KEYS)
    global_barrier[num_cores]()
    glm53_stamp(ST_QL_BAR_COMPRESS)
    comptime if PREFILL:
        _pf_stamp(pf_stamp, _PF_W_COMPRESS)
    var run_v3 = False
    comptime if PREFILL:
        run_v3 = pf3
    if run_v3:
        # The bitmap overlays the `selection` region (rows x 64 or 1024 words
        # fit the 2051-word rows); no score matrix and no ranked selection.
        comptime if PREFILL:
            if pf3l:
                qsa_score_select_prefill_stream_body[
                    idx_heads,
                    idx_dim,
                    ratio,
                    num_cores,
                    QSA_V3_LONG_PAGES,
                    DEFERRED=kv_deferred,
                ](
                    region[UInt32](arena, r.selection),
                    idx_roped,
                    _f16(a.pooled_keys),
                    _u32(a.pool_rows),
                    _i32(a.positions),
                    _u32(a.row_offsets),
                    rows,
                    a.batch,
                    a.max_blocks,
                    a.pool_stride,
                    Float32(1) / score_scale,
                    a.pool_elems,
                )
            else:
                qsa_score_select_prefill_body[
                    idx_heads,
                    idx_dim,
                    ratio,
                    num_cores,
                    QSA_V3_PAGES,
                    DEFERRED=kv_deferred,
                ](
                    region[UInt32](arena, r.selection),
                    idx_roped,
                    _f16(a.pooled_keys),
                    _u32(a.pool_rows),
                    _i32(a.positions),
                    _u32(a.row_offsets),
                    rows,
                    a.batch,
                    a.max_blocks,
                    a.pool_stride,
                    Float32(1) / score_scale,
                    a.pool_elems,
                )
        glm53_stamp(ST_QL_BLOCK_SCORE)
        global_barrier[num_cores]()
        comptime if PREFILL:
            _pf_stamp(pf_stamp, _PF_W_SCORE)
            _pf_stamp(pf_stamp, _PF_W_SELECT)
    else:
        # Decode has one query tile per sequence: its key tiles go over the cores.
        comptime if not PREFILL:
            qsa_block_score_decode_hvx[
                idx_heads, idx_dim, ratio, num_cores, kv_deferred
            ](
                scores,
                idx_roped,
                _f16(a.pooled_keys),
                _u32(a.pool_rows),
                _i32(a.positions),
                _u32(a.row_offsets),
                ncols,
                a.batch,
                a.max_blocks,
                a.pool_stride,
                Float32(1) / score_scale,
                a.pool_elems,
            )
        else:
            qsa_block_score_pool_npu_hmx[
                idx_heads,
                idx_dim,
                ratio,
                QSA_SCORE_HMX_KEY_TILE,
                num_cores,
                SPLIT_KEYS=False,
                DEFERRED=kv_deferred,
            ](
                scores,
                idx_roped,
                _f16(a.pooled_keys),
                _u32(a.pool_rows),
                _i32(a.positions),
                _u32(a.row_offsets),
                ncols,
                a.batch,
                a.max_blocks,
                a.pool_stride,
                Float32(1) / score_scale,
                a.pool_elems,
            )
        glm53_stamp(ST_QL_BLOCK_SCORE)
        global_barrier[num_cores]()
        glm53_stamp(ST_QL_BAR_SCORE)
        comptime if PREFILL:
            _pf_stamp(pf_stamp, _PF_W_SCORE)
        # Decode: a row per core, split over the core's HVX lanes.
        qsa_select_body[num_cores, SPLIT=not PREFILL](
            scores, selection, counts, _i32(a.positions), rows, ncols
        )
        glm53_stamp(ST_QL_SELECT)
        comptime if PREFILL:
            _pf_stamp(pf_stamp, _PF_W_SELECT)
    # Nothing before the barrier after the rope store reads the selection:
    # the rope store reads neither `selection` nor `counts`, and its VTCM
    # (the decode stage's; the prefill one uses none) is past the select's.
    comptime if DBG == 8:
        global_barrier[num_cores]()
        # Debug: the selection (token indices, int32) and counts. The
        # selection row is [TOP_K * ratio] wide; counts one i32 per row.
        # Both dump into out_hs reinterpreted (2 fp16 slots per i32).
        _dbg_dump_i32(selection, _WIDTH, rows, _f16(a.out_hs), stream)
        # counts land past the selection columns of each row (int32 units): the
        # host reads [t, _WIDTH] selection then counts at column _WIDTH.
        if Int(npu_core_idx()) == 0 and Int(npu_thread_idx()) == 0:
            for t in range(rows):
                _f16(a.out_hs).unsafe_bitcast[Int32]().unsafe_offset(
                    t * (stream // 2) + _WIDTH
                )[] = counts.unsafe_offset(t)[]
        return
    # Rotate q and k, store k and v, then the selected attention.
    comptime if PREFILL:
        comptime if kv_deferred:
            rope_split_store_paged_ragged_rows_device[
                num_cores=num_cores, interleaved=False, deferred_kv=True
            ](
                qkv_k,
                _f16(a.freqs),
                q_roped,
                _u32(a.row_offsets),
                _u32(a.cache_lengths),
                deferred_pool[DType.float16](_f16(a.kv_blocks), a.kv_elems),
                _u32(a.kv_lut),
                rows,
                a.batch,
                Q,
                (n_q + 2) * head_dim,
                head_dim,
                1,
                a.num_layers,
                a.page_size,
                a.lut_stride,
                a.layer_idx,
                _i32(a.rope_base),
            )
        else:
            rope_split_store_paged_ragged_rows_device[
                num_cores=num_cores,
                interleaved=False,
                mx_block=mxint8_block[head_dim]() if KV_I8 else 0,
            ](
                qkv_k,
                _f16(a.freqs),
                q_roped,
                _u32(a.row_offsets),
                _u32(a.cache_lengths),
                _f16(a.kv_blocks),
                _u32(a.kv_lut),
                rows,
                a.batch,
                Q,
                (n_q + 2) * head_dim,
                head_dim,
                1,
                a.num_layers,
                a.page_size,
                a.lut_stride,
                a.layer_idx,
                _i32(a.rope_base),
            )
    else:
        qsa_rope_store_stage[num_cores, n_q, head_dim, KV_I8, kv_deferred](
            qkv_k,
            _f16(a.freqs),
            q_roped,
            _u32(a.row_offsets),
            _u32(a.cache_lengths),
            _f16(a.kv_blocks),
            _u32(a.kv_lut),
            rows,
            a.batch,
            a.num_layers,
            a.page_size,
            a.lut_stride,
            a.layer_idx,
            _i32(a.rope_base),
            a.kv_elems,
        )
    glm53_stamp(ST_QL_ROPE_STORE)
    global_barrier[num_cores]()
    comptime if PREFILL:
        _pf_stamp(pf_stamp, _PF_W_ROPE)
    comptime if DBG == 7:
        _dbg_dump(q_roped, Q, rows, _f16(a.out_hs), stream)
        return
    var run_gate_fused = False
    comptime if PREFILL:
        run_gate_fused = pf3 and pf_gate
    var attn_dst = attn
    if run_gate_fused:
        attn_dst = gated
    var hvx_attn = False
    comptime if not PREFILL:
        hvx_attn = True
        qsa_attn_decode_partial_stage[
            num_cores, n_q, head_dim, _WIDTH, KV_I8, kv_deferred
        ](
            q_roped,
            _f16(a.kv_blocks),
            region[Float32](arena, r.partials),
            selection,
            counts,
            _u32(a.kv_lut),
            _u32(a.cache_lengths),
            rows,
            a.lut_stride,
            a.num_layers,
            Int(a.layer_idx),
            scale,
            a.page_size,
            a.kv_elems,
        )
        global_barrier[num_cores]()
        qsa_attn_decode_merge_gate_stage[num_cores, n_q, head_dim](
            region[Float32](arena, r.partials), qg, gated, rows
        )
    else:
        _attention_stage[num_cores, n_q, head_dim, KV_I8, kv_deferred](
            q_roped,
            _f16(a.kv_blocks),
            attn_dst,
            _u32(a.row_offsets),
            _u32(a.kv_lut),
            selection,
            counts,
            rows,
            a.lut_stride,
            a.num_layers,
            a.layer_idx,
            a.batch,
            scale,
            a.page_size,
            pf2,
            pf3,
            _u32(a.cache_lengths),
            region[UInt32](arena, r.selection),
            run_gate_fused,
            qg,
            pf3l,
            a.kv_elems,
        )
    glm53_stamp(ST_QL_ATTENTION)
    comptime if PREFILL:
        _pf_stamp_core(pf_stamp, _PF_W_ATTN_CORE)
    global_barrier[num_cores]()
    comptime if PREFILL:
        _pf_stamp(pf_stamp, _PF_W_ATTN)
    comptime if DBG == 3:
        _dbg_dump(attn, Q, rows, _f16(a.out_hs), stream)
        return
    if hvx_attn:
        glm53_stamp(ST_QL_GATE)
    elif not run_gate_fused:
        qsa_gate_stage[num_cores, n_q, head_dim](attn, qg, gated, rows)
        glm53_stamp(ST_QL_GATE)
        global_barrier[num_cores]()
    comptime if PREFILL:
        _pf_stamp(pf_stamp, _PF_W_GATE)
    comptime if DBG == 4:
        _dbg_dump(gated, Q, rows, _f16(a.out_hs), stream)
        return
    comptime if wide:
        pass  # `_P_OUT` runs `o_proj` over all rows (above).
    elif PREFILL and dense_mx:
        gemm_mxfp8_stage[num_cores, True](
            attn_out, gated, _u8(a.o_proj), rows, Q, a.hidden
        )
    elif PREFILL:
        gemm_fp16_stage[num_cores](
            attn_out, gated, _f16(a.o_proj), b_scratch, rows, Q, a.hidden
        )
    elif dense_mx:
        # `gated` is whole in DDR (the barrier above); each core stages it
        # once and the prestaged-A GEMV runs `o_proj` in place.
        comptime assert Q % 128 == 0, "o_proj's K must be whole MXFP8 chunks"
        _stage_x[MR](gated, rows, Q)
        gdn_gemv_mxfp8_prestaged[num_cores, MR](
            attn_out,
            _u8(a.o_proj),
            a.hidden,
            attn_out,
            _u8(a.o_proj),
            0,
            _x_slot(),
            rows,
            Q,
        )
        glm53_stamp(ST_QL_GEMV_O)
    else:
        _gemv_rows[num_cores, MR](
            attn_out, gated, _f16(a.o_proj), rows, Q, a.hidden
        )
        glm53_stamp(ST_QL_GEMV_O)


@always_inline
def _decode_scratch[
    TOP_K: Int,
    n_q: Int,
    head_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    moe_impl: Int,
    lwf: Int,
    wide: Bool = False,
](
    hidden: Int,
    hc: Int,
    lowrank: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    max_blocks: Int,
) -> QsaDecodeScratch:
    """The one decode-arena layout: launch sizing and the bodies share it."""
    return QsaDecodeScratch(
        qwen4_exp_moe_max_rows[TOP_K],
        TOP_K,
        hidden,
        hc,
        lowrank,
        E,
        moe_dim,
        shared_dim,
        n_q,
        head_dim,
        idx_heads,
        idx_dim,
        max_blocks + _SPARE_BLOCKS,
        moe_impl == 1 or (lwf & WF_SHARED_MX8) != 0,
        moe_impl == 1,
        QWEN4_EXP_MOE_MAX_ROWS if hc_once_for[lwf] else 0,
        wide,
    )


@always_inline
def _advance_row_group(mut a: QsaArgs, rows: Int):
    """Moves every per-row operand of `a` past a group of `rows` rows."""
    a.hs += rows * a.hc * a.hidden * 2
    a.out_hs += rows * a.hc * a.hidden * 2
    a.cache_lengths += rows * 4
    a.kv_lut += rows * a.lut_stride * 4
    a.idx_lut += rows * a.idx_lut_stride * 4
    a.idx_cache_lengths += rows * 4
    a.positions += rows * 4
    a.key_counts += rows * 4
    a.pool_rows += rows * 4
    a.rope_base += rows * 4


@always_inline
def _decode_body[
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
    rotary_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    idx_rotary: Int,
    ratio: Int,
    TOP_K: Int,
    norm_eps: Float32,
    idx_eps: Float32,
    hc_eps: Float32,
    scale: Float32,
    score_scale: Float32,
    ar_stage: Int,
    moe_impl: Int = 0,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
    hc_once: Bool = False,
    KV_I8: Bool = False,
    wide: Bool = False,
    kv_deferred: Bool = False,
](a: QsaArgs, first: Bool, last: Bool, part: Int, row0: Int):
    """The decode body for one row group (`tokens == batch`); `lwf` is the
    `w_fmt` slice (see the GDN kernel). `part` masks `_P_A`, `_P_MIX` and
    `_P_TAIL`; with `hc_once` they are three calls over all rows or a group.
    `wide` splits the mixer (`_P_PROJ`, `_P_MIX`, `_P_OUT`): the shared stages
    run once over all rows."""
    comptime MR = qwen4_exp_moe_max_rows[TOP_K]
    comptime dense_mx = (lwf & WF_DENSE_MX8) != 0
    comptime shared_mx8 = (lwf & WF_SHARED_MX8) != 0
    comptime a_resident = HCA_NEXT_RESIDENT and not dense_mx
    # The wide flavor prefetches only the MoE's shared expert (above
    # `RESIDENT_TOP`, outside every slot its stages use).
    comptime hcs_pf_on = dense_mx and ar_stage != 0 and not wide
    var hcs_pf = HcsPrefetch.none()
    var rows = a.tokens
    var sc = _decode_scratch[
        TOP_K, n_q, head_dim, idx_heads, idx_dim, moe_impl, lwf, wide
    ](a.hidden, a.hc, a.lowrank, a.E, a.moe_dim, a.shared_dim, a.max_blocks)
    var arena = _u8(a.arena)
    comptime HR = max(MR, 32) if wide else MR
    var sa = HcSiteScratch(sc.hc_a, HR, a.hidden, a.hc, a.lowrank)
    var sb = HcSiteScratch(sc.hc_b, HR, a.hidden, a.hc, a.lowrank)
    var x_a = region[Float16](
        arena, sc.xa_all if hc_once else sa.x
    ).unsafe_offset(row0 * a.hidden)
    var inject_a = region[Float16](
        arena, sc.inject_a_all if hc_once else sa.inject
    ).unsafe_offset(row0 * a.hc)
    var x_b = region[Float16](arena, sc.xb_all if hc_once else sb.x)
    var inject_b = region[Float16](
        arena, sc.inject_b_all if hc_once else sb.inject
    )
    var attn_out = region[Float16](arena, sc.r.attn_out)
    var mid_hs = region[Float16](arena, sc.mid_hs).unsafe_offset(
        row0 * a.hc * a.hidden
    )
    var moe_out = region[Float16](arena, sc.moe_out)
    var router_idx = region[Int32](arena, sc.router_idx)
    var hs = _f16(a.hs)
    var do_a = (part & _P_A) != 0
    var do_mix = (part & _P_MIX) != 0
    var do_mixer = do_mix
    var do_out = do_mix
    comptime if wide:
        do_out = (part & _P_OUT) != 0
        do_mixer = do_mix or do_out or (part & _P_PROJ) != 0
    # Both HC reads take the HMX arm past its crossover (all rows at once); the
    # wide flavor has no HC prefetch or resident `W_down` to wait on.
    var hc_hmx = False
    comptime if wide and hc_once and dense_mx:
        comptime assert (
            not a_resident and not hcs_pf_on
        ), "the HMX HC read leaves a prefetched W_down unwaited"
        hc_hmx = dense_arm(STAGE_HC, rows) == ARM_HMX
    var pf = last or not hc_once
    if do_a:
        prefetch_code_first()
    if first and do_a:
        glm53_stamp_open(arena.unsafe_offset(sc.total))

    if do_a:
        # 1. Site A read; ends with a global barrier. With `HCA_RESIDENT_VALID` the
        # previous layer's kernel left this layer's `W_down` rows in
        # `NEXT_HCA_DOWN_SLOT` (next-layer prefetch, as in `gdn_layer.mojo`).
        if hc_hmx:
            hc_read_decode_hmx[num_cores, hc_eps, ST_QL_HC_A_NORM](
                x_a,
                inject_a,
                hs,
                _f16(a.hc_norm),
                _f16(a.hc_down).unsafe_bitcast[UInt8](),
                _f16(a.hc_up).unsafe_bitcast[UInt8](),
                _f16(a.hc_inject),
                arena,
                sa,
                rows,
                a.hidden,
                a.hc,
                a.lowrank,
            )
        else:
            hc_read_decode_body[
                num_cores,
                HC_DECODE_MAX_ROWS,
                hc_eps,
                stamp_base=ST_QL_HC_A_NORM,
                down_resident=a_resident,
                down_slot=NEXT_HCA_DOWN_SLOT,
                mxfp8=dense_mx,
            ](
                x_a,
                inject_a,
                hs,
                _f16(a.hc_norm),
                _f16(a.hc_down).unsafe_bitcast[UInt8](),
                _f16(a.hc_up).unsafe_bitcast[UInt8](),
                _f16(a.hc_inject),
                arena,
                sa,
                rows,
                a.hidden,
                a.hc,
                a.lowrank,
                0,
                False,
                (a.hca_flags & HCA_RESIDENT_VALID) != 0,
            )
        glm53_stamp(ST_QL_HC_A_READ)
        prefetch_code_rest()
    if do_mixer:
        # 2. The mixer through `o_proj`, then its allreduce in place.
        _qsa_mixer[
            False,
            num_cores,
            n_q,
            head_dim,
            rotary_dim,
            idx_heads,
            idx_dim,
            idx_rotary,
            ratio,
            MR,
            norm_eps,
            idx_eps,
            scale,
            score_scale,
            _dbg_stage[ar_stage],
            dense_mx,
            KV_I8,
            wide and dense_mx,
            kv_deferred,
        ](
            a,
            sc.r,
            x_a,
            arena,
            mix_part=part & (_P_PROJ | _P_MIX | _P_OUT),
            row0=row0,
        )
        comptime if _dbg_stage[ar_stage] != 0:
            if last:
                glm53_stamp_close()
            return
        comptime if wide:
            if not do_out:
                return
        comptime if ar_stage != 0:
            # The MoE's router slice streams into `ROUTER_SLOT` on the DMA thread
            # across the allreduce (the mixer is done with that VTCM); the deferred
            # wait follows it, ordered by the barrier after site A's write.
            var router_handle: UInt32 = 0
            var shared_handles = SharedHandles(fill=0)
            comptime if moe_impl == 1 and not wide:
                if pf:
                    router_handle = moe_router_prefetch_begin[num_cores](
                        _f16(a.router_w), a.E, a.hidden
                    )
            comptime if moe_impl == 1 and shared_mx8:
                if pf:
                    shared_handles = moe_shared_prefetch_begin[
                        FFN_W_MXFP8, num_cores
                    ](
                        _f16(a.sh_gate).unsafe_bitcast[UInt8](),
                        _f16(a.sh_down).unsafe_bitcast[UInt8](),
                        a.hidden,
                        a.shared_dim,
                    )
            comptime if hcs_pf_on:
                if pf:
                    hcs_pf = hcs_prefetch_begin(
                        _f16(a.mb_down).unsafe_bitcast[UInt8](),
                        _f16(a.mb_up).unsafe_bitcast[UInt8](),
                        rows,
                        a.hidden,
                    )
            qwen4_exp_allreduce_phase[num_cores, stamp_base=ST_QL_AR_A](
                attn_out,
                rows * a.hidden * 2,
                a.n_ranks,
                _u8(a.data),
                _u8(a.tcm),
                _u32(a.signals),
            )
            comptime if hcs_pf_on:
                hcs_prefetch_wait(hcs_pf)
            comptime if moe_impl == 1 and not wide:
                if pf:
                    moe_router_prefetch_wait[num_cores](router_handle, a.E)
            comptime if moe_impl == 1 and shared_mx8:
                if pf:
                    moe_shared_prefetch_wait[FFN_W_MXFP8, num_cores](
                        shared_handles, a.hidden, a.shared_dim
                    )
        else:
            global_barrier[num_cores]()
            glm53_stamp(ST_QL_AR_A)
            glm53_stamp(ST_QL_AR_A + 1)
            glm53_stamp(ST_QL_AR_A + 2)
        comptime if ar_stage == 5:
            # Debug: the allreduced mixer output, `[T, hidden]`.
            _dbg_dump(attn_out, a.hidden, rows, _f16(a.out_hs), a.hc * a.hidden)
            if last:
                glm53_stamp_close()
            return
        # 3. Site A write, site B read, the MoE (its own allreduce), site B write.
        prefetch_code_more(1)
        hc_write_body[num_cores](
            mid_hs, hs, attn_out, inject_a, rows, a.hidden, a.hc
        )
        glm53_stamp(ST_QL_HC_A_WRITE)
        global_barrier[num_cores]()
        glm53_stamp(ST_QL_BAR_HC_A_WRITE)
    if (part & _P_TAIL) == 0:
        return
    if hc_hmx:
        hc_read_decode_hmx[num_cores, hc_eps, ST_QL_HC_B_NORM](
            x_b,
            inject_b,
            mid_hs,
            _f16(a.mb_norm),
            _f16(a.mb_down).unsafe_bitcast[UInt8](),
            _f16(a.mb_up).unsafe_bitcast[UInt8](),
            _f16(a.mb_inject),
            arena,
            sb,
            rows,
            a.hidden,
            a.hc,
            a.lowrank,
        )
    else:
        hc_read_decode_body[
            num_cores,
            HC_DECODE_MAX_ROWS,
            hc_eps,
            stamp_base=ST_QL_HC_B_NORM,
            mxfp8=dense_mx,
            stream_prefetched=hcs_pf_on,
        ](
            x_b,
            inject_b,
            mid_hs,
            _f16(a.mb_norm),
            _f16(a.mb_down).unsafe_bitcast[UInt8](),
            _f16(a.mb_up).unsafe_bitcast[UInt8](),
            _f16(a.mb_inject),
            arena,
            sb,
            rows,
            a.hidden,
            a.hc,
            a.lowrank,
        )
    glm53_stamp(ST_QL_HC_B_READ)
    var moe_ranks = a.n_ranks if ar_stage != 0 else 1
    var next_handle: UInt32 = 0
    var prefetch_next = (a.hca_flags & HCA_PREFETCH_NEXT) != 0 and not dense_mx
    moe_half_body[
        num_cores,
        TOP_K,
        shared_mxfp6=moe_impl == 1 or shared_mx8,
        moe_impl=moe_impl,
        split_ar=HCA_NEXT_RESIDENT,
        w_e=w_e,
        shared_mx8=shared_mx8,
        router_prefetched=moe_impl == 1 and ar_stage != 0 and not wide,
        shared_resident=moe_impl == 1 and shared_mx8 and ar_stage != 0,
        router_wide=wide,
    ](
        moe_out,
        router_idx,
        arena,
        x_b,
        _f16(a.router_w),
        _f16(a.sh_gate).unsafe_bitcast[UInt8](),
        _f16(a.sh_up).unsafe_bitcast[UInt8](),
        _f16(a.sh_down).unsafe_bitcast[UInt8](),
        _f16(a.sh_scale),
        _u8(a.w_gate_up),
        _u8(a.w_down_e),
        _u8(a.sh_gate_up),
        rows,
        a.hidden,
        a.E,
        a.moe_dim,
        a.shared_dim,
        moe_ranks,
        _u8(a.data),
        _u8(a.tcm),
        _u32(a.signals),
    )
    # next-layer prefetch: the next layer's site-A `W_down` rows into `NEXT_HCA_DOWN_SLOT`
    # from every core's DMA thread between the MoE allreduce's barriers.
    comptime if HCA_NEXT_RESIDENT:
        if prefetch_next:
            next_handle = hc_down_prefetch_begin[num_cores, NEXT_HCA_DOWN_SLOT](
                _f16(a.next_hca_down), a.lowrank, a.hc * a.hidden
            )
        qwen4_exp_allreduce_end[num_cores, ST_QE_AR](
            moe_out, rows * a.hidden * 2, moe_ranks, _u8(a.data)
        )
    # The MoE's allreduce ends with a global barrier, which orders every
    # core's `moe_out` before site B's write reads it; with `ar_stage == 0`
    # the MoE has no allreduce and the layer keeps its own.
    comptime if ar_stage == 0:
        global_barrier[num_cores]()
    glm53_stamp(ST_QL_BAR_MOE)
    hc_write_body[num_cores](
        _f16(a.out_hs),
        mid_hs,
        moe_out,
        inject_b,
        rows,
        a.hidden,
        a.hc,
    )
    glm53_stamp(ST_QL_HC_B_WRITE)
    # The next launch reads the slot without a wait.
    comptime if HCA_NEXT_RESIDENT:
        if prefetch_next:
            hc_down_prefetch_wait[num_cores, NEXT_HCA_DOWN_SLOT](
                next_handle, a.lowrank, a.hc * a.hidden
            )
    if last:
        glm53_stamp_close()


@always_inline
def _prefill_a_body[
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
    rotary_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    idx_rotary: Int,
    ratio: Int,
    TOP_K: Int,
    norm_eps: Float32,
    idx_eps: Float32,
    hc_eps: Float32,
    scale: Float32,
    score_scale: Float32,
    ar_stage: Int,
    lwf: Int = 0,
    KV_I8: Bool = False,
    kv_deferred: Bool = False,
](a: QsaArgs):
    """The prefill read half: site A read through `o_proj`; `attn_out` is this
    rank's partial. `lwf` bit 0 (`WF_DENSE_MX8`): the site read and the five
    projections read the MXFP8 `dense_*` grids in place (`gemm_mxfp8_stage`)."""
    comptime dense_mx = (lwf & WF_DENSE_MX8) != 0
    var knobs = a.hca_flags
    var rows = a.tokens
    var sc = QsaPrefillScratch(
        a.rows_cap,
        TOP_K,
        a.hidden,
        a.hc,
        a.lowrank,
        a.E,
        a.moe_dim,
        a.shared_dim,
        n_q,
        head_dim,
        idx_heads,
        idx_dim,
        _pf_ncols(a.max_blocks, a.hca_flags),
        a.b_scratch_bytes,
    )
    var arena = _u8(a.arena)
    var sa = HcSiteScratch(0, a.rows_cap, a.hidden, a.hc, a.lowrank)
    var x_a = region[Float16](arena, sa.x)
    var inject_a = region[Float16](arena, sa.inject)
    var b_scratch = region[UInt8](arena, sc.b_scratch)
    var pf_stamp = 0
    if (knobs & QSA_PF_KNOB_STAMPS) != 0:
        pf_stamp = a.arena + _pf_stamp_offset(sc.total)
    _pf_stamp(pf_stamp, _PF_W_ENTRY)
    if sp_hc_pre(a.hca_flags):
        # Sequence-parallel: site A's read on this rank's rows only, into the
        # slice buffer (`moe_out`, idle until the MoE); the mixer launch follows
        # the allgather.
        global_barrier[num_cores]()
        var sl = sp_hc_slice(a.hca_flags, rows, a.n_ranks)
        hc_read_prefill_body[num_cores, hc_eps, False, dense_mx](
            region[Float16](arena, sc.moe_out),
            inject_a,
            _f16(a.hs).unsafe_offset(sl[0] * a.hc * a.hidden),
            _f16(a.hc_norm),
            _f16(a.hc_down).unsafe_bitcast[UInt8](),
            _f16(a.hc_up).unsafe_bitcast[UInt8](),
            _f16(a.hc_inject),
            arena,
            sa,
            b_scratch,
            sl[1],
            a.hidden,
            a.hc,
            a.lowrank,
            (a.hca_flags & QSA_PF_KNOB_HC_PIPE) != 0,
        )
        return
    if not sp_hc_on(a.hca_flags):
        hc_read_prefill_body[num_cores, hc_eps, False, dense_mx](
            x_a,
            inject_a,
            _f16(a.hs),
            _f16(a.hc_norm),
            _f16(a.hc_down).unsafe_bitcast[UInt8](),
            _f16(a.hc_up).unsafe_bitcast[UInt8](),
            _f16(a.hc_inject),
            arena,
            sa,
            b_scratch,
            rows,
            a.hidden,
            a.hc,
            a.lowrank,
            (a.hca_flags & QSA_PF_KNOB_HC_PIPE) != 0,
        )
    _pf_stamp(pf_stamp, _PF_W_HC)
    _qsa_mixer[
        True,
        num_cores,
        n_q,
        head_dim,
        rotary_dim,
        idx_heads,
        idx_dim,
        idx_rotary,
        ratio,
        qwen4_exp_moe_max_rows[TOP_K],
        norm_eps,
        idx_eps,
        scale,
        score_scale,
        _dbg_stage[ar_stage],
        dense_mx,
        KV_I8,
        kv_deferred=kv_deferred,
    ](
        a,
        sc.r,
        x_a,
        b_scratch,
        (knobs & QSA_PF_KNOB_V2) != 0,
        pf_stamp,
        (knobs & QSA_PF_KNOB_V3) != 0,
        (knobs & QSA_PF_KNOB_GATEFUSE) != 0,
        (knobs & QSA_PF_KNOB_S2B) != 0,
        (knobs & QSA_PF_KNOB_V3_LONG) != 0,
    )
    _pf_stamp(pf_stamp, _PF_W_END)
    if (
        pf_stamp != 0
        and Int(npu_core_idx()) == 0
        and Int(npu_thread_idx()) == 0
    ):
        _pf_put(pf_stamp, _PF_W_MAGIC, _PF_MAGIC)


@always_inline
def _prefill_b_body[
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    TOP_K: Int,
    hc_eps: Float32,
    skip_moe: Bool,
    dump_ar: Bool,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
](
    a: QsaArgs,
    moe_plan0: Int = 0,
    moe_plan1: Int = 0,
    moe_plan2: Int = 0,
    moe_plan3: Int = 0,
):
    """The prefill MoE half: site A write from the allreduced `ar_out`, site B
    read, the MoE partial into `moe_out`. Site B reuses site A's scratch: the
    write has run (a global barrier) before the read overwrites it."""
    comptime dense_mx = (lwf & WF_DENSE_MX8) != 0
    comptime shared_mx8 = (lwf & WF_SHARED_MX8) != 0
    var rows = a.tokens
    var sc = QsaPrefillScratch(
        a.rows_cap,
        TOP_K,
        a.hidden,
        a.hc,
        a.lowrank,
        a.E,
        a.moe_dim,
        a.shared_dim,
        n_q,
        head_dim,
        idx_heads,
        idx_dim,
        _pf_ncols(a.max_blocks, a.hca_flags),
        a.b_scratch_bytes,
    )
    var arena = _u8(a.arena)
    var sa = HcSiteScratch(0, a.rows_cap, a.hidden, a.hc, a.lowrank)
    var x_b = region[Float16](arena, sa.x)
    var inject = region[Float16](arena, sa.inject)
    var ar_out = region[Float16](arena, sc.ar_out)
    var mid_hs = region[Float16](arena, sc.mid_hs)
    var moe_out = region[Float16](arena, sc.moe_out)
    var moe_arena = arena.unsafe_offset(sc.moe_arena)
    var b_scratch = region[UInt8](arena, sc.b_scratch)
    comptime if dump_ar:
        # Debug (`ar_stage == 5`): the allreduced mixer output.
        _dbg_dump(ar_out, a.hidden, rows, _f16(a.out_hs), a.hc * a.hidden)
        return
    if sp_hc_pre(a.hca_flags):
        # Sequence-parallel: site A's write from the reduce-scattered `ar_out`
        # and site B's read, on this rank's rows; `moe_out` holds the slice.
        var sl = sp_hc_slice(a.hca_flags, rows, a.n_ranks)
        hc_write_body[num_cores](
            mid_hs,
            _f16(a.hs).unsafe_offset(sl[0] * a.hc * a.hidden),
            ar_out,
            inject,
            sl[1],
            a.hidden,
            a.hc,
        )
        global_barrier[num_cores]()
        hc_read_prefill_body[num_cores, hc_eps, False, dense_mx](
            moe_out,
            inject,
            mid_hs,
            _f16(a.mb_norm),
            _f16(a.mb_down).unsafe_bitcast[UInt8](),
            _f16(a.mb_up).unsafe_bitcast[UInt8](),
            _f16(a.mb_inject),
            arena,
            sa,
            b_scratch,
            sl[1],
            a.hidden,
            a.hc,
            a.lowrank,
            (a.hca_flags & QSA_PF_KNOB_HC_PIPE) != 0,
        )
        return
    if not sp_hc_on(a.hca_flags):
        hc_write_body[num_cores](
            mid_hs, _f16(a.hs), ar_out, inject, rows, a.hidden, a.hc
        )
        global_barrier[num_cores]()
        hc_read_prefill_body[num_cores, hc_eps, False, dense_mx](
            x_b,
            inject,
            mid_hs,
            _f16(a.mb_norm),
            _f16(a.mb_down).unsafe_bitcast[UInt8](),
            _f16(a.mb_up).unsafe_bitcast[UInt8](),
            _f16(a.mb_inject),
            arena,
            sa,
            b_scratch,
            rows,
            a.hidden,
            a.hc,
            a.lowrank,
            (a.hca_flags & QSA_PF_KNOB_HC_PIPE) != 0,
        )
    comptime if not skip_moe:
        var run_old = True
        comptime if shared_mx8:
            if (a.hca_flags & MOE_PREFILL_MEGA_BIT) != 0:
                run_old = False
                qwen4_exp_moe_prefill_mega_body[
                    num_cores, TOP_K, 6, w_e == FFN_W_MXFP4
                ](
                    moe_out,
                    moe_arena,
                    x_b,
                    _f16(a.router_w),
                    _f16(a.sh_gate),
                    _f16(a.sh_down),
                    _f16(a.sh_scale),
                    _u8(a.w_gate_up),
                    _u8(a.w_down_e),
                    rows,
                    a.hidden,
                    a.E,
                    a.moe_dim,
                    a.shared_dim,
                    moe_plan0,
                    moe_plan1,
                    moe_plan2,
                    moe_plan3,
                    (a.hca_flags & MOE_PREFILL_ROLES_BIT) != 0,
                )
        if run_old:
            qwen4_exp_moe_prefill_body[
                num_cores,
                TOP_K,
                mxfp4=w_e == FFN_W_MXFP4,
                shared_mx8=shared_mx8,
            ](
                moe_out,
                moe_arena,
                x_b,
                _f16(a.router_w),
                _f16(a.sh_gate),
                _f16(a.sh_up),
                _f16(a.sh_down),
                _f16(a.sh_scale),
                _u8(a.w_gate_up),
                _u8(a.w_down_e),
                rows,
                a.hidden,
                a.E,
                a.moe_dim,
                a.shared_dim,
            )


@always_inline
def _prefill_c_body[
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    TOP_K: Int,
    skip_moe: Bool,
](a: QsaArgs):
    """The prefill write half: site B write, `out_hs = mid_hs + 2 sigmoid(inject / hc) * moe_ar`.
    """
    var sc = QsaPrefillScratch(
        a.rows_cap,
        TOP_K,
        a.hidden,
        a.hc,
        a.lowrank,
        a.E,
        a.moe_dim,
        a.shared_dim,
        n_q,
        head_dim,
        idx_heads,
        idx_dim,
        _pf_ncols(a.max_blocks, a.hca_flags),
        a.b_scratch_bytes,
    )
    var arena = _u8(a.arena)
    var sa = HcSiteScratch(0, a.rows_cap, a.hidden, a.hc, a.lowrank)
    var inject = region[Float16](arena, sa.inject)
    var mid_hs = region[Float16](arena, sc.mid_hs)
    var moe_ar = region[Float16](arena, sc.moe_ar)
    if sp_hc_on(a.hca_flags):
        # Sequence-parallel: site B's write on this rank's rows, reading the
        # reduce-scattered `moe_ar`; the last layer writes only the slice's last
        # row, to the staging region past the layout.
        var sl = sp_hc_slice(a.hca_flags, a.tokens, a.n_ranks)
        if sp_hc_last(a.hca_flags):
            # Only the slice's last row is gathered (see the launcher).
            var r = sl[1] - 1
            hc_write_body[num_cores](
                region[Float16](arena, sc.total),
                mid_hs.unsafe_offset(r * a.hc * a.hidden),
                moe_ar.unsafe_offset(r * a.hidden),
                inject.unsafe_offset(r * a.hc),
                1,
                a.hidden,
                a.hc,
            )
        else:
            hc_write_body[num_cores](
                _f16(a.out_hs).unsafe_offset(sl[0] * a.hc * a.hidden),
                mid_hs,
                moe_ar,
                inject,
                sl[1],
                a.hidden,
                a.hc,
            )
        global_barrier[num_cores]()
        return
    comptime if skip_moe:
        # Debug only (`ar_stage == 2`): `out_hs = mid_hs`.
        if Int(npu_core_idx()) == 0 and Int(npu_thread_idx()) == 0:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    mid_hs.unsafe_bitcast[UInt8](),
                    a.tokens * a.hc * a.hidden * 2,
                    _f16(a.out_hs).unsafe_bitcast[UInt8](),
                    0,
                )
            )
    else:
        hc_write_body[num_cores](
            _f16(a.out_hs), mid_hs, moe_ar, inject, a.tokens, a.hidden, a.hc
        )


@always_inline
def _qsa_layer_body[
    PHASE: Int,
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
    rotary_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    idx_rotary: Int,
    ratio: Int,
    TOP_K: Int,
    norm_eps: Float32,
    idx_eps: Float32,
    hc_eps: Float32,
    scale: Float32,
    score_scale: Float32,
    ar_stage: Int,
    moe_impl: Int = 0,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
    KV_I8: Bool = False,
    wide: Bool = False,
    kv_deferred: Bool = False,
](var a: QsaArgs):
    """Picks the phase's body at compile time, so each kernel instance holds
    only its own stages (and its own `_msa_selected_body` specialisation).
    `moe_impl` only applies to the decode body (prefill is untouched)."""
    comptime assert not wide or (
        (lwf & WF_DENSE_MX8) != 0 and PHASE == PHASE_DECODE
    ), "wide needs WF_DENSE_MX8 in lwf and the decode phase"
    comptime assert (
        not kv_deferred or PHASE == PHASE_DECODE or PHASE == PHASE_PREFILL_A
    ), "deferred KV is read by the decode and prefill-A bodies only"
    comptime if PHASE == PHASE_DECODE:
        # Row groups reuse the arena: `a` advances past each group and, from
        # the second, `row_offsets` is the arena's identity table. With
        # `hc_once_for[lwf]` the HC sites run once over all rows.
        comptime MR = qwen4_exp_moe_max_rows[TOP_K]
        comptime shared_mx8 = (lwf & WF_SHARED_MX8) != 0
        comptime hc_once = hc_once_for[lwf]
        comptime assert not wide or hc_once, "wide reads the HC sites once"
        var tokens = a.tokens
        var flags = a.hca_flags
        var hs_base = a.hs
        var out_hs_base = a.out_hs
        var groups = ceildiv(tokens, MR)
        # A debug stage stops each mixer call early: no tail step then.
        comptime dbg_stop = _dbg_stage[ar_stage] != 0 or ar_stage == 5
        var steps = groups
        comptime if hc_once:
            steps = groups + 1 if dbg_stop else groups + 2
        comptime if wide:
            # Site A, then the projections, the mixer core and `o_proj` +
            # allreduce + site A's write, each over all rows, then the tail.
            groups = 1
            steps = 5
        var row_ids = (
            a.arena
            + _decode_scratch[
                TOP_K, n_q, head_dim, idx_heads, idx_dim, moe_impl, lwf, wide
            ](
                a.hidden,
                a.hc,
                a.lowrank,
                a.E,
                a.moe_dim,
                a.shared_dim,
                a.max_blocks,
            ).row_ids
        )
        for step in range(steps):
            var g = step
            var part = _P_ALL
            comptime if hc_once:
                g = max(step - 1, 0)
                part = _P_MIX
                if step == 0:
                    part = _P_A
                elif step == groups + 1:
                    part = _P_TAIL
                    g = 0
            comptime if wide:
                g = 0
                part = _P_MIX
                if step == 0:
                    part = _P_A
                elif step == 1:
                    part = _P_PROJ
                elif step == 3:
                    part = _P_OUT
                elif step == 4:
                    part = _P_TAIL
            var n = min(MR, tokens - g * MR)
            var first = g == 0
            var last = g + 1 == groups
            a.tokens = n
            a.batch = n
            comptime if hc_once:
                if part == _P_A:
                    a.tokens = tokens
                    a.batch = tokens
                    last = False
                elif part == _P_TAIL:
                    a.tokens = tokens
                    a.batch = tokens
                    a.hs = hs_base
                    a.out_hs = out_hs_base
                    first = False
                    last = True
            comptime if wide:
                if part == _P_PROJ or part == _P_MIX or part == _P_OUT:
                    a.tokens = tokens
                    a.batch = tokens
                    a.hs = hs_base
                    first = False
                    last = part == _P_OUT
            a.hca_flags = flags
            if g > 0:
                a.hca_flags &= ~HCA_RESIDENT_VALID
            if g + 1 < groups:
                a.hca_flags &= ~HCA_PREFETCH_NEXT
            _decode_body[
                num_cores,
                n_q,
                head_dim,
                rotary_dim,
                idx_heads,
                idx_dim,
                idx_rotary,
                ratio,
                TOP_K,
                norm_eps,
                idx_eps,
                hc_eps,
                scale,
                score_scale,
                ar_stage,
                moe_impl,
                w_e,
                lwf,
                hc_once,
                KV_I8,
                wide,
                kv_deferred,
            ](a, first, last, part, g * MR if part == _P_MIX else 0)
            comptime if hc_once:
                if part == _P_MIX and g + 1 < groups:
                    if g == 0:
                        qwen4_exp_write_row_ids(_u32(row_ids), MR)
                        global_barrier[num_cores]()
                    a.row_offsets = row_ids
                    _advance_row_group(a, MR)
            else:
                if g + 1 < groups:
                    global_barrier[num_cores]()
                    if g == 0:
                        qwen4_exp_write_row_ids(_u32(row_ids), MR)
                        global_barrier[num_cores]()
                    a.row_offsets = row_ids
                    _advance_row_group(a, MR)
    elif PHASE == PHASE_PREFILL_A:
        _prefill_a_body[
            num_cores,
            n_q,
            head_dim,
            rotary_dim,
            idx_heads,
            idx_dim,
            idx_rotary,
            ratio,
            TOP_K,
            norm_eps,
            idx_eps,
            hc_eps,
            scale,
            score_scale,
            ar_stage,
            lwf,
            KV_I8,
            kv_deferred,
        ](a)
    elif PHASE == PHASE_PREFILL_B:
        _prefill_b_body[
            num_cores,
            n_q,
            head_dim,
            idx_heads,
            idx_dim,
            TOP_K,
            hc_eps,
            ar_stage == 2,
            ar_stage == 5,
            w_e,
            lwf,
        ](a)
    else:
        _prefill_c_body[
            num_cores, n_q, head_dim, idx_heads, idx_dim, TOP_K, ar_stage == 2
        ](a)


@inline(.never)
def qwen4_exp_qsa_layer_kernel[
    PHASE: Int,
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
    rotary_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    idx_rotary: Int,
    ratio: Int,
    TOP_K: Int,
    norm_eps: Float32,
    idx_eps: Float32,
    hc_eps: Float32,
    scale: Float32,
    score_scale: Float32,
    ar_stage: Int,
    moe_impl: Int = 0,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
    IDX_I8: Bool = False,
    KV_I8: Bool = False,
    wide: Bool = False,
    KV_DEFERRED: Bool = False,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hc_norm: F16Ptr,
    hc_down: F16Ptr,
    hc_up: F16Ptr,
    hc_inject: F16Ptr,
    wq: F16Ptr,
    wk: F16Ptr,
    wv: F16Ptr,
    q_norm: F16Ptr,
    k_norm: F16Ptr,
    freqs: F16Ptr,
    idx_qk_w: F16Ptr,
    idx_q_norm: F16Ptr,
    idx_k_norm: F16Ptr,
    idx_rotary_table: F16Ptr,
    o_proj: F16Ptr,
    kv_blocks: F16Ptr,
    cache_lengths: U32Ptr,
    kv_lut: U32Ptr,
    idx_blocks: F16Ptr,
    idx_lut: U32Ptr,
    idx_cache_lengths: U32Ptr,
    row_offsets: U32Ptr,
    positions: I32Ptr,
    key_counts: I32Ptr,
    pooled_keys: F16Ptr,
    pool_rows: U32Ptr,
    mb_norm: F16Ptr,
    mb_down: F16Ptr,
    mb_up: F16Ptr,
    mb_inject: F16Ptr,
    router_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down_e: U8Ptr,
    sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    rope_base: I32Ptr,
    idx_scales: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    max_blocks: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    idx_page_size: Int,
    idx_lut_stride: Int,
    idx_layers: Int,
    layer_idx: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    hca_flags: Int,
    pool_stride: Int,
    kv_bias: Int,
    idx_bias: Int,
    scales_bias: Int,
    pool_bias: Int,
    kv_elems: Int,
    idx_bytes: Int,
    scales_elems: Int,
    pool_elems: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The entry of every phase (`PHASE`), see the module docstring. `IDX_I8`
    and `KV_I8` mark int8 index and main caches; `KV_DEFERRED` passes the KV
    pool as a handle of `kv_elems` 64-element units."""
    comptime assert not wide or (
        (lwf & WF_DENSE_MX8) != 0 and PHASE == PHASE_DECODE
    ), "wide needs WF_DENSE_MX8 in lwf and the decode phase"
    _qsa_layer_body[
        PHASE,
        num_cores,
        n_q,
        head_dim,
        rotary_dim,
        idx_heads,
        idx_dim,
        idx_rotary,
        ratio,
        TOP_K,
        norm_eps,
        idx_eps,
        hc_eps,
        scale,
        score_scale,
        ar_stage,
        moe_impl,
        w_e,
        lwf,
        KV_I8,
        wide,
        KV_DEFERRED,
    ](
        QsaArgs(
            out_hs,
            hs,
            arena,
            hc_norm,
            hc_down,
            hc_up,
            hc_inject,
            wq,
            wk,
            wv,
            q_norm,
            k_norm,
            freqs,
            idx_qk_w,
            idx_q_norm,
            idx_k_norm,
            idx_rotary_table,
            o_proj,
            kv_blocks,
            cache_lengths,
            kv_lut,
            idx_blocks,
            idx_lut,
            idx_cache_lengths,
            row_offsets,
            positions,
            key_counts,
            pooled_keys,
            pool_rows,
            mb_norm,
            mb_down,
            mb_up,
            mb_inject,
            router_w,
            sh_gate,
            sh_up,
            sh_down,
            sh_scale,
            w_gate_up,
            w_down_e,
            sh_gate_up,
            next_hca_down,
            rope_base,
            idx_scales,
            hidden,
            hc,
            lowrank,
            E,
            moe_dim,
            shared_dim,
            n_ranks,
            tokens,
            batch,
            max_blocks,
            page_size,
            lut_stride,
            num_layers,
            idx_page_size,
            idx_lut_stride,
            idx_layers,
            layer_idx,
            rows_cap,
            b_scratch_bytes,
            hca_flags,
            pool_stride,
            data,
            tcm,
            signals,
            1 if IDX_I8 else 0,
            kv_bias,
            idx_bias,
            scales_bias,
            pool_bias,
            kv_elems,
            idx_bytes,
            scales_elems,
            pool_elems,
        )
    )


@inline(.never)
def qwen4_exp_qsa_layer_kernel_packed[
    PHASE: Int,
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
    rotary_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    idx_rotary: Int,
    ratio: Int,
    TOP_K: Int,
    norm_eps: Float32,
    idx_eps: Float32,
    hc_eps: Float32,
    scale: Float32,
    score_scale: Float32,
    ar_stage: Int,
    moe_impl: Int = 0,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
    IDX_I8: Bool = False,
    KV_I8: Bool = False,
    wide: Bool = False,
    KV_DEFERRED: Bool = False,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hc_norm: F16Ptr,
    hc_down: F16Ptr,
    hc_up: F16Ptr,
    hc_inject: F16Ptr,
    wq: F16Ptr,
    wk: F16Ptr,
    wv: F16Ptr,
    q_norm: F16Ptr,
    k_norm: F16Ptr,
    freqs: F16Ptr,
    idx_qk_w: F16Ptr,
    idx_q_norm: F16Ptr,
    idx_k_norm: F16Ptr,
    idx_rotary_table: F16Ptr,
    o_proj: F16Ptr,
    kv_blocks: F16Ptr,
    cache_lengths: U32Ptr,
    kv_lut: U32Ptr,
    idx_blocks: F16Ptr,
    idx_lut: U32Ptr,
    idx_cache_lengths: U32Ptr,
    row_offsets: U32Ptr,
    positions: I32Ptr,
    key_counts: I32Ptr,
    pooled_keys: F16Ptr,
    pool_rows: U32Ptr,
    mb_norm: F16Ptr,
    mb_down: F16Ptr,
    mb_up: F16Ptr,
    mb_inject: F16Ptr,
    router_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down_e: U8Ptr,
    sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    rope_base: I32Ptr,
    idx_scales: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    max_blocks: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    idx_page_size: Int,
    idx_lut_stride: Int,
    idx_layers: Int,
    layer_idx: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    hca_flags: Int,
    pool_stride: Int,
    kv_bias: Int,
    idx_bias: Int,
    scales_bias: Int,
    pool_bias: Int,
    kv_elems: Int,
    idx_bytes: Int,
    scales_elems: Int,
    pool_elems: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Packed-launch entry: `fix` rebases the pointer arguments."""
    comptime assert not wide or (
        (lwf & WF_DENSE_MX8) != 0 and PHASE == PHASE_DECODE
    ), "wide needs WF_DENSE_MX8 in lwf and the decode phase"
    var raw = StaticTuple[Int, 44](
        Int(out_hs),
        Int(hs),
        Int(arena),
        Int(hc_norm),
        Int(hc_down),
        Int(hc_up),
        Int(hc_inject),
        Int(wq),
        Int(wk),
        Int(wv),
        Int(q_norm),
        Int(k_norm),
        Int(freqs),
        Int(idx_qk_w),
        Int(idx_q_norm),
        Int(idx_k_norm),
        Int(idx_rotary_table),
        Int(o_proj),
        Int(kv_blocks),
        Int(cache_lengths),
        Int(kv_lut),
        Int(idx_blocks),
        Int(idx_lut),
        Int(idx_cache_lengths),
        Int(row_offsets),
        Int(positions),
        Int(key_counts),
        Int(pooled_keys),
        Int(pool_rows),
        Int(mb_norm),
        Int(mb_down),
        Int(mb_up),
        Int(mb_inject),
        Int(router_w),
        Int(sh_gate),
        Int(sh_up),
        Int(sh_down),
        Int(sh_scale),
        Int(w_gate_up),
        Int(w_down_e),
        Int(sh_gate_up),
        Int(next_hca_down),
        Int(rope_base),
        Int(idx_scales),
    )
    qwen4_exp_qsa_layer_kernel[
        PHASE,
        num_cores,
        n_q,
        head_dim,
        rotary_dim,
        idx_heads,
        idx_dim,
        idx_rotary,
        ratio,
        TOP_K,
        norm_eps,
        idx_eps,
        hc_eps,
        scale,
        score_scale,
        ar_stage,
        moe_impl,
        w_e,
        lwf,
        IDX_I8,
        KV_I8,
        wide,
        KV_DEFERRED,
    ](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Float16](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[Float16](raw, fix, 4),
        layer_ptr[Float16](raw, fix, 5),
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
        layer_ptr[Float16](raw, fix, 16),
        layer_ptr[Float16](raw, fix, 17),
        layer_ptr[Float16](raw, fix, 18),
        layer_ptr[UInt32](raw, fix, 19),
        layer_ptr[UInt32](raw, fix, 20),
        layer_ptr[Float16](raw, fix, 21),
        layer_ptr[UInt32](raw, fix, 22),
        layer_ptr[UInt32](raw, fix, 23),
        layer_ptr[UInt32](raw, fix, 24),
        layer_ptr[Int32](raw, fix, 25),
        layer_ptr[Int32](raw, fix, 26),
        layer_ptr[Float16](raw, fix, 27),
        layer_ptr[UInt32](raw, fix, 28),
        layer_ptr[Float16](raw, fix, 29),
        layer_ptr[Float16](raw, fix, 30),
        layer_ptr[Float16](raw, fix, 31),
        layer_ptr[Float16](raw, fix, 32),
        layer_ptr[Float16](raw, fix, 33),
        layer_ptr[Float16](raw, fix, 34),
        layer_ptr[Float16](raw, fix, 35),
        layer_ptr[Float16](raw, fix, 36),
        layer_ptr[Float16](raw, fix, 37),
        layer_ptr[UInt8](raw, fix, 38),
        layer_ptr[UInt8](raw, fix, 39),
        layer_ptr[UInt8](raw, fix, 40),
        layer_ptr[Float16](raw, fix, 41),
        layer_ptr[Int32](raw, fix, 42),
        layer_ptr[Float16](raw, fix, 43),
        hidden,
        hc,
        lowrank,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        max_blocks,
        page_size,
        lut_stride,
        num_layers,
        idx_page_size,
        idx_lut_stride,
        idx_layers,
        layer_idx,
        rows_cap,
        b_scratch_bytes,
        hca_flags,
        pool_stride,
        kv_bias,
        idx_bias,
        scales_bias,
        pool_bias,
        kv_elems,
        idx_bytes,
        scales_elems,
        pool_elems,
        data,
        tcm,
        signals,
    )


@inline(.never)
def qwen4_exp_qsa_layer_prefill_b_kernel[
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
    rotary_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    idx_rotary: Int,
    ratio: Int,
    TOP_K: Int,
    norm_eps: Float32,
    idx_eps: Float32,
    hc_eps: Float32,
    scale: Float32,
    score_scale: Float32,
    ar_stage: Int,
    moe_impl: Int = 0,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hc_norm: F16Ptr,
    hc_down: F16Ptr,
    hc_up: F16Ptr,
    hc_inject: F16Ptr,
    wq: F16Ptr,
    wk: F16Ptr,
    wv: F16Ptr,
    q_norm: F16Ptr,
    k_norm: F16Ptr,
    freqs: F16Ptr,
    idx_qk_w: F16Ptr,
    idx_q_norm: F16Ptr,
    idx_k_norm: F16Ptr,
    idx_rotary_table: F16Ptr,
    o_proj: F16Ptr,
    kv_blocks: F16Ptr,
    cache_lengths: U32Ptr,
    kv_lut: U32Ptr,
    idx_blocks: F16Ptr,
    idx_lut: U32Ptr,
    idx_cache_lengths: U32Ptr,
    row_offsets: U32Ptr,
    positions: I32Ptr,
    key_counts: I32Ptr,
    pooled_keys: F16Ptr,
    pool_rows: U32Ptr,
    mb_norm: F16Ptr,
    mb_down: F16Ptr,
    mb_up: F16Ptr,
    mb_inject: F16Ptr,
    router_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down_e: U8Ptr,
    sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    rope_base: I32Ptr,
    idx_scales: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    max_blocks: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    idx_page_size: Int,
    idx_lut_stride: Int,
    idx_layers: Int,
    layer_idx: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    hca_flags: Int,
    pool_stride: Int,
    kv_bias: Int,
    idx_bias: Int,
    scales_bias: Int,
    pool_bias: Int,
    kv_elems: Int,
    idx_bytes: Int,
    scales_elems: Int,
    pool_elems: Int,
    moe_plan0: Int,
    moe_plan1: Int,
    moe_plan2: Int,
    moe_plan3: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The entry of the prefill the prefill MoE half phase:
    `qwen4_exp_qsa_layer_kernel`'s operands plus the FFN Mega arm's four tile
    words (`moe_plan0..3`, from `qwen_mega_plan` on the host."""
    _prefill_b_body[
        num_cores,
        n_q,
        head_dim,
        idx_heads,
        idx_dim,
        TOP_K,
        hc_eps,
        ar_stage == 2,
        ar_stage == 5,
        w_e,
        lwf,
    ](
        QsaArgs(
            out_hs,
            hs,
            arena,
            hc_norm,
            hc_down,
            hc_up,
            hc_inject,
            wq,
            wk,
            wv,
            q_norm,
            k_norm,
            freqs,
            idx_qk_w,
            idx_q_norm,
            idx_k_norm,
            idx_rotary_table,
            o_proj,
            kv_blocks,
            cache_lengths,
            kv_lut,
            idx_blocks,
            idx_lut,
            idx_cache_lengths,
            row_offsets,
            positions,
            key_counts,
            pooled_keys,
            pool_rows,
            mb_norm,
            mb_down,
            mb_up,
            mb_inject,
            router_w,
            sh_gate,
            sh_up,
            sh_down,
            sh_scale,
            w_gate_up,
            w_down_e,
            sh_gate_up,
            next_hca_down,
            rope_base,
            idx_scales,
            hidden,
            hc,
            lowrank,
            E,
            moe_dim,
            shared_dim,
            n_ranks,
            tokens,
            batch,
            max_blocks,
            page_size,
            lut_stride,
            num_layers,
            idx_page_size,
            idx_lut_stride,
            idx_layers,
            layer_idx,
            rows_cap,
            b_scratch_bytes,
            hca_flags,
            pool_stride,
            data,
            tcm,
            signals,
            0,
            kv_bias,
            idx_bias,
            scales_bias,
            pool_bias,
            kv_elems,
            idx_bytes,
            scales_elems,
            pool_elems,
        ),
        moe_plan0,
        moe_plan1,
        moe_plan2,
        moe_plan3,
    )


@inline(.never)
def qwen4_exp_qsa_layer_prefill_b_kernel_packed[
    num_cores: Int,
    n_q: Int,
    head_dim: Int,
    rotary_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    idx_rotary: Int,
    ratio: Int,
    TOP_K: Int,
    norm_eps: Float32,
    idx_eps: Float32,
    hc_eps: Float32,
    scale: Float32,
    score_scale: Float32,
    ar_stage: Int,
    moe_impl: Int = 0,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hc_norm: F16Ptr,
    hc_down: F16Ptr,
    hc_up: F16Ptr,
    hc_inject: F16Ptr,
    wq: F16Ptr,
    wk: F16Ptr,
    wv: F16Ptr,
    q_norm: F16Ptr,
    k_norm: F16Ptr,
    freqs: F16Ptr,
    idx_qk_w: F16Ptr,
    idx_q_norm: F16Ptr,
    idx_k_norm: F16Ptr,
    idx_rotary_table: F16Ptr,
    o_proj: F16Ptr,
    kv_blocks: F16Ptr,
    cache_lengths: U32Ptr,
    kv_lut: U32Ptr,
    idx_blocks: F16Ptr,
    idx_lut: U32Ptr,
    idx_cache_lengths: U32Ptr,
    row_offsets: U32Ptr,
    positions: I32Ptr,
    key_counts: I32Ptr,
    pooled_keys: F16Ptr,
    pool_rows: U32Ptr,
    mb_norm: F16Ptr,
    mb_down: F16Ptr,
    mb_up: F16Ptr,
    mb_inject: F16Ptr,
    router_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down_e: U8Ptr,
    sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    rope_base: I32Ptr,
    idx_scales: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    max_blocks: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    idx_page_size: Int,
    idx_lut_stride: Int,
    idx_layers: Int,
    layer_idx: Int,
    rows_cap: Int,
    b_scratch_bytes: Int,
    hca_flags: Int,
    pool_stride: Int,
    kv_bias: Int,
    idx_bias: Int,
    scales_bias: Int,
    pool_bias: Int,
    kv_elems: Int,
    idx_bytes: Int,
    scales_elems: Int,
    pool_elems: Int,
    moe_plan0: Int,
    moe_plan1: Int,
    moe_plan2: Int,
    moe_plan3: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Packed-launch entry: `fix` rebases the pointer arguments."""
    var raw = StaticTuple[Int, 44](
        Int(out_hs),
        Int(hs),
        Int(arena),
        Int(hc_norm),
        Int(hc_down),
        Int(hc_up),
        Int(hc_inject),
        Int(wq),
        Int(wk),
        Int(wv),
        Int(q_norm),
        Int(k_norm),
        Int(freqs),
        Int(idx_qk_w),
        Int(idx_q_norm),
        Int(idx_k_norm),
        Int(idx_rotary_table),
        Int(o_proj),
        Int(kv_blocks),
        Int(cache_lengths),
        Int(kv_lut),
        Int(idx_blocks),
        Int(idx_lut),
        Int(idx_cache_lengths),
        Int(row_offsets),
        Int(positions),
        Int(key_counts),
        Int(pooled_keys),
        Int(pool_rows),
        Int(mb_norm),
        Int(mb_down),
        Int(mb_up),
        Int(mb_inject),
        Int(router_w),
        Int(sh_gate),
        Int(sh_up),
        Int(sh_down),
        Int(sh_scale),
        Int(w_gate_up),
        Int(w_down_e),
        Int(sh_gate_up),
        Int(next_hca_down),
        Int(rope_base),
        Int(idx_scales),
    )
    qwen4_exp_qsa_layer_prefill_b_kernel[
        num_cores,
        n_q,
        head_dim,
        rotary_dim,
        idx_heads,
        idx_dim,
        idx_rotary,
        ratio,
        TOP_K,
        norm_eps,
        idx_eps,
        hc_eps,
        scale,
        score_scale,
        ar_stage,
        moe_impl,
        w_e,
        lwf,
    ](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Float16](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[Float16](raw, fix, 4),
        layer_ptr[Float16](raw, fix, 5),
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
        layer_ptr[Float16](raw, fix, 16),
        layer_ptr[Float16](raw, fix, 17),
        layer_ptr[Float16](raw, fix, 18),
        layer_ptr[UInt32](raw, fix, 19),
        layer_ptr[UInt32](raw, fix, 20),
        layer_ptr[Float16](raw, fix, 21),
        layer_ptr[UInt32](raw, fix, 22),
        layer_ptr[UInt32](raw, fix, 23),
        layer_ptr[UInt32](raw, fix, 24),
        layer_ptr[Int32](raw, fix, 25),
        layer_ptr[Int32](raw, fix, 26),
        layer_ptr[Float16](raw, fix, 27),
        layer_ptr[UInt32](raw, fix, 28),
        layer_ptr[Float16](raw, fix, 29),
        layer_ptr[Float16](raw, fix, 30),
        layer_ptr[Float16](raw, fix, 31),
        layer_ptr[Float16](raw, fix, 32),
        layer_ptr[Float16](raw, fix, 33),
        layer_ptr[Float16](raw, fix, 34),
        layer_ptr[Float16](raw, fix, 35),
        layer_ptr[Float16](raw, fix, 36),
        layer_ptr[Float16](raw, fix, 37),
        layer_ptr[UInt8](raw, fix, 38),
        layer_ptr[UInt8](raw, fix, 39),
        layer_ptr[UInt8](raw, fix, 40),
        layer_ptr[Float16](raw, fix, 41),
        layer_ptr[Int32](raw, fix, 42),
        layer_ptr[Float16](raw, fix, 43),
        hidden,
        hc,
        lowrank,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        max_blocks,
        page_size,
        lut_stride,
        num_layers,
        idx_page_size,
        idx_lut_stride,
        idx_layers,
        layer_idx,
        rows_cap,
        b_scratch_bytes,
        hca_flags,
        pool_stride,
        kv_bias,
        idx_bias,
        scales_bias,
        pool_bias,
        kv_elems,
        idx_bytes,
        scales_elems,
        pool_elems,
        moe_plan0,
        moe_plan1,
        moe_plan2,
        moe_plan3,
        data,
        tcm,
        signals,
    )


# ---------------------------------------------------------------------------
# Host side.


@fieldwise_init
struct KvWindows(TrivialRegisterPassable):
    """The `(delta, length)` descriptor window of each window-able view (main
    KV, index keys, index scales, pooled keys); a zero length is the whole
    view, and no length at all is today's whole-slab launch."""

    var kv_delta: Int
    var kv_len: Int
    var idx_delta: Int
    var idx_len: Int
    var scales_delta: Int
    var scales_len: Int
    var pool_delta: Int
    var pool_len: Int
    var freqs_len: Int
    var idx_rotary_len: Int

    @staticmethod
    def whole() -> Self:
        return Self(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    def active(self) -> Bool:
        return (
            self.kv_len > 0
            or self.idx_len > 0
            or self.scales_len > 0
            or self.pool_len > 0
            or self.freqs_len > 0
            or self.idx_rotary_len > 0
        )


def _qsa_enqueue[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    packed_arg_types: TypeList[Trait=AnyType, ...],
    //,
    kernel: def(*args: *declared_arg_types) thin -> None,
    packed_kernel: def(*args: *packed_arg_types) thin -> None,
    num_ints: Int,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR],
    ints: StaticTuple[Int, num_ints],
    rank: Int,
    n_ranks: Int,
    windowed: Bool,
    deltas: StaticTuple[UInt64, _NPTR],
    lengths: StaticTuple[UInt64, _NPTR],
    deferred: StaticTuple[Bool, _NPTR] = StaticTuple[Bool, _NPTR](fill=False),
) raises:
    """One launch: through `enqueue_layer_extents` with the windows (and the
    deferred slots), else `enqueue_layer`; `packed_kernel` per
    `QWEN4_EXP_PACK_LAYERS`."""
    comptime if QWEN4_EXP_PACK_LAYERS:
        if windowed:
            enqueue_layer_extents[packed_kernel, packed=True](
                ctx,
                ptrs,
                ints,
                UInt32(rank),
                UInt32(n_ranks),
                deltas,
                lengths,
                deferred,
            )
        else:
            enqueue_layer[packed_kernel, packed=True](
                ctx, ptrs, ints, UInt32(rank), UInt32(n_ranks)
            )
    else:
        if windowed:
            enqueue_layer_extents[kernel](
                ctx,
                ptrs,
                ints,
                UInt32(rank),
                UInt32(n_ranks),
                deltas,
                lengths,
                deferred,
            )
        else:
            enqueue_layer[kernel](
                ctx, ptrs, ints, UInt32(rank), UInt32(n_ranks)
            )


def _launch_keys(
    lens: Pointer[UInt32, MutUnsafeAnyOrigin],
    offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
) -> Int:
    """The most keys a sequence of the launch holds once its rows are in:
    its cache length plus its rows."""
    var keys = 0
    for r in range(batch):
        var fresh = Int(offsets.unsafe_offset(r + 1)[]) - Int(
            offsets.unsafe_offset(r)[]
        )
        keys = max(keys, Int(lens.unsafe_offset(r)[]) + fresh)
    return keys


def _qsa_windows[
    idx_i8: Bool
](
    ctx: DeviceContext,
    name: StaticString,
    kv: Pointer[NoneType, MutUnsafeAnyOrigin],
    idx: Pointer[NoneType, MutUnsafeAnyOrigin],
    scales: Pointer[NoneType, MutUnsafeAnyOrigin],
    pooled: Pointer[NoneType, MutUnsafeAnyOrigin],
    kv_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lens: Pointer[UInt32, MutUnsafeAnyOrigin],
    idx_lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    idx_lens: Pointer[UInt32, MutUnsafeAnyOrigin],
    offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    pool_rows: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    kv_lut_stride: Int,
    idx_lut_stride: Int,
    kv_view: Tuple[Int, Int, Int],
    idx_view: Tuple[Int, Int, Int],
    scales_view: Tuple[Int, Int],
    pool_view: Tuple[Int, Int],
) raises -> KvWindows:
    """The windows of the views a launch touches. A paged view is `(pages,
    page_size, page_bytes)`, scales `(pages, page_bytes)` on the index
    pages, the pool `(rows, row_bytes)`."""
    var kv_w = page_window(
        name,
        kv_lut,
        kv_lens,
        offsets,
        batch,
        kv_lut_stride,
        kv_view[1],
        kv_view[0],
    )
    var kv_s = window_slot(
        ctx,
        kv,
        kv_w[0] * kv_view[2],
        (kv_w[0] + kv_w[1]) * kv_view[2],
        kv_view[0] * kv_view[2],
    )
    var idx_w = page_window(
        name,
        idx_lut,
        idx_lens,
        offsets,
        batch,
        idx_lut_stride,
        idx_view[1],
        idx_view[0],
    )
    var idx_s = window_slot(
        ctx,
        idx,
        idx_w[0] * idx_view[2],
        (idx_w[0] + idx_w[1]) * idx_view[2],
        idx_view[0] * idx_view[2],
    )
    var sc_s = (0, 0)
    comptime if idx_i8:
        if idx_w[0] + idx_w[1] > scales_view[0]:
            raise Error(name, ": index page past the scales view")
        sc_s = window_slot(
            ctx,
            scales,
            idx_w[0] * scales_view[1],
            (idx_w[0] + idx_w[1]) * scales_view[1],
            scales_view[0] * scales_view[1],
        )
    var pool_w = row_window(name, pool_rows, batch, pool_view[0])
    var pool_s = window_slot(
        ctx,
        pooled,
        pool_w[0] * pool_view[1],
        (pool_w[0] + pool_w[1]) * pool_view[1],
        pool_view[0] * pool_view[1],
    )
    return KvWindows(
        kv_s[0],
        kv_s[1],
        idx_s[0],
        idx_s[1],
        sc_s[0],
        sc_s[1],
        pool_s[0],
        pool_s[1],
        0,
        0,
    )


def _qsa_rope_windows(
    ctx: DeviceContext,
    name: StaticString,
    w: KvWindows,
    freqs: Pointer[NoneType, MutUnsafeAnyOrigin],
    idx_rotary: Pointer[NoneType, MutUnsafeAnyOrigin],
    need: Int,
    freqs_view: Tuple[Int, Int],
    idx_rotary_view: Tuple[Int, Int],
) raises -> KvWindows:
    """`w` plus prefix windows over the rotary tables `(rows, row_bytes)`:
    a launch maps rows up to `need` (its `_launch_keys`), whatever
    `max_length` is. Text requests only: the query positions are then
    `cache + row offset`, so none passes `need`."""
    var f_rows = row_prefix_rows(name, need, freqs_view[0])
    var i_rows = row_prefix_rows(name, need, idx_rotary_view[0])
    var out = w
    out.freqs_len = prefix_window_len(
        ctx, freqs, f_rows, freqs_view[0], freqs_view[1]
    )
    out.idx_rotary_len = prefix_window_len(
        ctx, idx_rotary, i_rows, idx_rotary_view[0], idx_rotary_view[1]
    )
    return out


def _qsa_decode_launch[
    n_q: Int,
    head_dim: Int,
    rotary_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    idx_rotary: Int,
    ratio: Int,
    TOP_K: Int,
    norm_eps: Float32,
    idx_eps: Float32,
    hc_eps: Float32,
    scale: Float32,
    score_scale: Float32,
    ar_stage: Int,
    moe_impl: Int,
    w_e: Int,
    lwf: Int,
    idx_i8: Bool,
    kv_i8: Bool,
    wide: Bool,
    kv_deferred: Bool,
](
    ctx: DeviceContext,
    mut all_ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR],
    deltas: StaticTuple[UInt64, _NPTR],
    lengths: StaticTuple[UInt64, _NPTR],
    deferred: StaticTuple[Bool, _NPTR],
    windowed: Bool,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    max_blocks: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    idx_page_size: Int,
    idx_lut_stride: Int,
    idx_layers: Int,
    layer_idx: Int,
    rank: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    hca_flags: Int,
    pool_stride: Int,
    kv_bias: Int,
    idx_bias: Int,
    scales_bias: Int,
    pool_bias: Int,
    kv_elems: Int,
    idx_bytes: Int,
    scales_elems: Int,
    pool_elems: Int,
) raises:
    """The decode launch of `_qsa_layer_launch`: the arena (the row-wide
    layout with `wide`), the ints and the kernel."""
    var rows_cap = qwen4_exp_moe_max_rows[TOP_K]
    var arena = dragonfly_layer_decode_arena(
        ctx,
        "QSA",
        _decode_scratch[
            TOP_K, n_q, head_dim, idx_heads, idx_dim, moe_impl, lwf, wide
        ](hidden, hc, lowrank, E, moe_dim, shared_dim, max_blocks).total
        # The stamps' slot region follows the scratch (decode kernel only).
        + (GLM53_TRACE_BYTES if DRAGONFLY_LAYER_STAMP else 0),
    )
    all_ptrs[_ARENA_PTR] = (
        arena.unsafe_ptr().as_unsafe_any_origin().unsafe_bitcast[NoneType]()
    )
    var ints = StaticTuple[Int, _NINT](
        hidden,
        hc,
        lowrank,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        max_blocks,
        page_size,
        lut_stride,
        num_layers,
        idx_page_size,
        idx_lut_stride,
        idx_layers,
        layer_idx,
        rows_cap,
        1,
        hca_flags,
        pool_stride,
        kv_bias,
        idx_bias,
        scales_bias,
        pool_bias,
        kv_elems,
        idx_bytes,
        scales_elems,
        pool_elems,
    )
    comptime kernel = qwen4_exp_qsa_layer_kernel[
        PHASE_DECODE,
        _LAYER_CORES,
        n_q,
        head_dim,
        rotary_dim,
        idx_heads,
        idx_dim,
        idx_rotary,
        ratio,
        TOP_K,
        norm_eps,
        idx_eps,
        hc_eps,
        scale,
        score_scale,
        ar_stage,
        moe_impl,
        w_e,
        lwf,
        idx_i8,
        kv_i8,
        wide,
        kv_deferred,
    ]
    comptime kernel_p = qwen4_exp_qsa_layer_kernel_packed[
        PHASE_DECODE,
        _LAYER_CORES,
        n_q,
        head_dim,
        rotary_dim,
        idx_heads,
        idx_dim,
        idx_rotary,
        ratio,
        TOP_K,
        norm_eps,
        idx_eps,
        hc_eps,
        scale,
        score_scale,
        ar_stage,
        moe_impl,
        w_e,
        lwf,
        idx_i8,
        kv_i8,
        wide,
        kv_deferred,
    ]
    _qsa_enqueue[kernel, kernel_p](
        ctx,
        all_ptrs,
        ints,
        rank,
        n_ranks,
        windowed,
        deltas,
        lengths,
        deferred,
    )
    _ = arena^


# TODO(HWONB-1659): the stride assumes about 76 executables per step; count
# executables per step instead before adding launches per layer.
comptime _MAP_FLUSH_QSA_LAYERS = 4
"""QSA layers per map-window flush, 3 flushes over a step's 12. A step loads
about 76 executables of 2 granules; a third of them leaves the kernels 96."""


def _qsa_layer_launch[
    n_q: Int,
    head_dim: Int,
    rotary_dim: Int,
    idx_heads: Int,
    idx_dim: Int,
    idx_rotary: Int,
    ratio: Int,
    TOP_K: Int,
    norm_eps: Float32,
    idx_eps: Float32,
    hc_eps: Float32,
    scale: Float32,
    score_scale: Float32,
    ar_stage: Int,
    moe_impl: Int = 0,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
    sp_last: Bool = False,
    sp_hc: Bool = False,
    idx_i8: Bool = False,
    map_kv: Int = 0,
    kv_i8: Bool = False,
    kv_deferred: Bool = False,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR],
    hidden: Int,
    hc: Int,
    lowrank: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    max_blocks: Int,
    page_size: Int,
    lut_stride: Int,
    num_layers: Int,
    idx_page_size: Int,
    idx_lut_stride: Int,
    idx_layers: Int,
    layer_idx: Int,
    rank: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    hca_flags: Int,
    pool_stride: Int,
    windows: KvWindows,
    launch_keys: Int = 0,
    kv_elems: Int = 0,
    idx_bytes: Int = 0,
    scales_elems: Int = 0,
    pool_elems: Int = 0,
) raises:
    """Allocates the arena, fills its slot and launches: the decode kernel, or
    the prefill kernels with the 2-stage allreduce between them."""
    var ncols = max_blocks + _SPARE_BLOCKS
    var all_ptrs = ptrs
    var deltas = StaticTuple[UInt64, _NPTR](fill=0)
    var lengths = StaticTuple[UInt64, _NPTR](fill=0)
    if windows.active():
        deltas[_KV_PTR] = UInt64(windows.kv_delta)
        lengths[_KV_PTR] = UInt64(windows.kv_len)
        deltas[_IDX_PTR] = UInt64(windows.idx_delta)
        lengths[_IDX_PTR] = UInt64(windows.idx_len)
        deltas[_SCALES_PTR] = UInt64(windows.scales_delta)
        lengths[_SCALES_PTR] = UInt64(windows.scales_len)
        deltas[_POOLED_PTR] = UInt64(windows.pool_delta)
        lengths[_POOLED_PTR] = UInt64(windows.pool_len)
        lengths[_FREQS_PTR] = UInt64(windows.freqs_len)
        lengths[_IDX_ROTARY_PTR] = UInt64(windows.idx_rotary_len)
        var shrinks = windows_shrink_map(ctx, ptrs, deltas, lengths)
        comptime if map_kv >= 2:
            print(
                "[qwen4_exp.qsa_layer] map_kv rank=",
                rank,
                " layer=",
                layer_idx,
                " windowed=",
                shrinks,
                " kv +",
                windows.kv_delta,
                "/",
                windows.kv_len,
                " idx +",
                windows.idx_delta,
                "/",
                windows.idx_len,
                " scales +",
                windows.scales_delta,
                "/",
                windows.scales_len,
                " pool +",
                windows.pool_delta,
                "/",
                windows.pool_len,
                sep="",
            )
        if not shrinks:
            deltas = StaticTuple[UInt64, _NPTR](fill=0)
            lengths = StaticTuple[UInt64, _NPTR](fill=0)
    # A deferred KV maps no window: the kernel maps the blocks it touches.
    var deferred = StaticTuple[Bool, _NPTR](fill=False)
    comptime if kv_deferred:
        # The index cache, its scales and the pooled keys share the slab.
        deltas[_KV_PTR] = 0
        lengths[_KV_PTR] = 0
        deferred[_KV_PTR] = True
        deltas[_IDX_PTR] = 0
        lengths[_IDX_PTR] = 0
        deferred[_IDX_PTR] = True
        deltas[_SCALES_PTR] = 0
        lengths[_SCALES_PTR] = 0
        deferred[_SCALES_PTR] = True
        deltas[_POOLED_PTR] = 0
        lengths[_POOLED_PTR] = 0
        deferred[_POOLED_PTR] = True
        # Cached executables fill the window until a launch's arguments evict
        # them, and in-kernel maps never do. AI200 check: AI200 runs the same
        # flush; the window was measured on AI100 only.
        if layer_idx % _MAP_FLUSH_QSA_LAYERS == 0:
            flush_map_window(ctx, ptrs, deferred)
    var windowed = (
        kv_deferred
        or lengths[_KV_PTR] != 0
        or lengths[_IDX_PTR] != 0
        or lengths[_SCALES_PTR] != 0
        or lengths[_POOLED_PTR] != 0
        or lengths[_FREQS_PTR] != 0
        or lengths[_IDX_ROTARY_PTR] != 0
    )
    var kv_bias = Int(deltas[_KV_PTR])
    var idx_bias = Int(deltas[_IDX_PTR])
    var scales_bias = Int(deltas[_SCALES_PTR])
    var pool_bias = Int(deltas[_POOLED_PTR])
    if tokens == batch and tokens <= QWEN4_EXP_MOE_MAX_ROWS:
        # Past one row group, with an HMX arm, the row-wide kernel (its own
        # arena layout); the narrow kernel is the unchanged group flow.
        var wide = False
        comptime if hc_once_for[lwf]:
            wide = tokens > qwen4_exp_moe_max_rows[TOP_K] and any_hmx_arm(
                tokens
            )
        if wide:
            _qsa_decode_launch[
                n_q,
                head_dim,
                rotary_dim,
                idx_heads,
                idx_dim,
                idx_rotary,
                ratio,
                TOP_K,
                norm_eps,
                idx_eps,
                hc_eps,
                scale,
                score_scale,
                ar_stage,
                moe_impl,
                w_e,
                lwf,
                idx_i8,
                kv_i8,
                hc_once_for[lwf],
                kv_deferred,
            ](
                ctx,
                all_ptrs,
                deltas,
                lengths,
                deferred,
                windowed,
                hidden,
                hc,
                lowrank,
                E,
                moe_dim,
                shared_dim,
                max_blocks,
                page_size,
                lut_stride,
                num_layers,
                idx_page_size,
                idx_lut_stride,
                idx_layers,
                layer_idx,
                rank,
                n_ranks,
                tokens,
                batch,
                hca_flags,
                pool_stride,
                kv_bias,
                idx_bias,
                scales_bias,
                pool_bias,
                kv_elems,
                idx_bytes,
                scales_elems,
                pool_elems,
            )
        else:
            _qsa_decode_launch[
                n_q,
                head_dim,
                rotary_dim,
                idx_heads,
                idx_dim,
                idx_rotary,
                ratio,
                TOP_K,
                norm_eps,
                idx_eps,
                hc_eps,
                scale,
                score_scale,
                ar_stage,
                moe_impl,
                w_e,
                lwf,
                idx_i8,
                kv_i8,
                False,
                kv_deferred,
            ](
                ctx,
                all_ptrs,
                deltas,
                lengths,
                deferred,
                windowed,
                hidden,
                hc,
                lowrank,
                E,
                moe_dim,
                shared_dim,
                max_blocks,
                page_size,
                lut_stride,
                num_layers,
                idx_page_size,
                idx_lut_stride,
                idx_layers,
                layer_idx,
                rank,
                n_ranks,
                tokens,
                batch,
                hca_flags,
                pool_stride,
                kv_bias,
                idx_bias,
                scales_bias,
                pool_bias,
                kv_elems,
                idx_bytes,
                scales_elems,
                pool_elems,
            )
        return
    # Power-of-two row classes, as the GDN layer op does: one arena per class
    # is kept per device and shared by every layer in stream order, so the
    # arenas stay at four sizes and are never live once per layer.
    var rows_cap = prefill_row_class(tokens)
    var b_bytes = _prefill_b_scratch_bytes(
        rows_cap, hidden, hc, lowrank, n_q, head_dim, idx_heads, idx_dim
    )
    # Prefill knobs, read on the host per launch and passed in the `hca_flags`
    # int slot (only the decode kernel reads it as K-d2 flags).
    var pf2_on = tokens <= _MSA_SORT_MAX_POS
    # The page-major dense walk needs 128-token pages and a bitmap row that
    # covers this launch's context: its own keys when the host knows them
    # (`launch_keys`), else the most `max_blocks` blocks of `ratio` keys hold.
    var ctx_keys = launch_keys if launch_keys > 0 else max_blocks * ratio
    var pf3_on = (
        tokens <= QSA_V3_MAX_ROWS
        and page_size == QSA_DENSE_PAGE
        and ctx_keys <= QSA_V3_LONG_PAGES * QSA_DENSE_PAGE
    )
    var pf3_long = pf3_on and ctx_keys > QSA_V3_PAGES * QSA_DENSE_PAGE
    # The V3 arms read no score matrix, so their arenas leave it out; the
    # kernels derive the same layout from the knob (`_pf_ncols`).
    var sc = QsaPrefillScratch(
        rows_cap,
        TOP_K,
        hidden,
        hc,
        lowrank,
        E,
        moe_dim,
        shared_dim,
        n_q,
        head_dim,
        idx_heads,
        idx_dim,
        _SPARE_BLOCKS if pf3_on else ncols,
        b_bytes,
    )
    # The row stage keeps the batch tables, the index page table and every
    # row's position in each Worker's VTCM.
    var pf_s2b = (
        tokens <= QSA_V3_MAX_ROWS
        and batch <= 32
        and batch * idx_lut_stride <= QSA_ROW_LUT_WORDS
    )
    var pf_knobs = (
        (QSA_PF_KNOB_V2 if pf2_on else 0)
        | (QSA_PF_KNOB_GATEFUSE if pf3_on else 0)
        | (QSA_PF_KNOB_S2B if pf_s2b else 0)
        | (QSA_PF_KNOB_V3 if pf3_on else 0)
        | (QSA_PF_KNOB_V3_LONG if pf3_long else 0)
        | QSA_PF_KNOB_HC_PIPE
    )
    # The FFN Mega arm and its thread-role bits ride in the knob word; its
    # tile words (zeros without an MXFP8 shared expert) go to the prefill MoE half as four
    # extra ints.
    var mega_plan = StaticTuple[Int, 4](fill=0)
    comptime if (lwf & WF_SHARED_MX8) != 0:
        var mega_flags = moe_prefill_mega_flags()
        if (mega_flags & MOE_PREFILL_MEGA_BIT) != 0:
            pf_knobs |= mega_flags
            mega_plan = qwen_mega_plan(
                hidden, moe_dim, shared_dim, TOP_K, tokens, w_e == FFN_W_MXFP4
            )
    var sp = (
        sp_hc
        and ar_stage <= 1
        and qwen4_exp_sp_hc_active(ctx, rank, tokens, batch, hidden, n_ranks)
    )
    # Class-sized and the same for SP and non-SP launches: one arena per class.
    var arena_bytes = sp_hc_arena_bytes(
        sc.total, sp_hc and ar_stage <= 1, rows_cap, n_ranks, hc, hidden
    )
    var arena = dragonfly_layer_decode_arena(ctx, "QSA_PF", arena_bytes)
    var base = arena.unsafe_ptr().as_unsafe_any_origin().unsafe_bitcast[UInt8]()
    all_ptrs[_ARENA_PTR] = base.unsafe_bitcast[NoneType]()
    var ints = StaticTuple[Int, _NINT](
        hidden,
        hc,
        lowrank,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        max_blocks,
        page_size,
        lut_stride,
        num_layers,
        idx_page_size,
        idx_lut_stride,
        idx_layers,
        layer_idx,
        rows_cap,
        b_bytes,
        pf_knobs,
        pool_stride,
        kv_bias,
        idx_bias,
        scales_bias,
        pool_bias,
        kv_elems,
        idx_bytes,
        scales_elems,
        pool_elems,
    )
    var ints_b = StaticTuple[Int, _NINT + 4](
        hidden,
        hc,
        lowrank,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        max_blocks,
        page_size,
        lut_stride,
        num_layers,
        idx_page_size,
        idx_lut_stride,
        idx_layers,
        layer_idx,
        rows_cap,
        b_bytes,
        pf_knobs,
        pool_stride,
        kv_bias,
        idx_bias,
        scales_bias,
        pool_bias,
        kv_elems,
        idx_bytes,
        scales_elems,
        pool_elems,
        mega_plan[0],
        mega_plan[1],
        mega_plan[2],
        mega_plan[3],
    )
    comptime kernel_a = qwen4_exp_qsa_layer_kernel[
        PHASE_PREFILL_A,
        _LAYER_CORES,
        n_q,
        head_dim,
        rotary_dim,
        idx_heads,
        idx_dim,
        idx_rotary,
        ratio,
        TOP_K,
        norm_eps,
        idx_eps,
        hc_eps,
        scale,
        score_scale,
        ar_stage,
        0,
        FFN_W_MXFP6,
        lwf,
        idx_i8,
        kv_i8,
        False,
        kv_deferred,
    ]
    comptime kernel_b = qwen4_exp_qsa_layer_prefill_b_kernel[
        _LAYER_CORES,
        n_q,
        head_dim,
        rotary_dim,
        idx_heads,
        idx_dim,
        idx_rotary,
        ratio,
        TOP_K,
        norm_eps,
        idx_eps,
        hc_eps,
        scale,
        score_scale,
        ar_stage,
        0,
        w_e,
        lwf,
    ]
    comptime kernel_c = qwen4_exp_qsa_layer_kernel[
        PHASE_PREFILL_C,
        _LAYER_CORES,
        n_q,
        head_dim,
        rotary_dim,
        idx_heads,
        idx_dim,
        idx_rotary,
        ratio,
        TOP_K,
        norm_eps,
        idx_eps,
        hc_eps,
        scale,
        score_scale,
        ar_stage,
    ]
    comptime kernel_a_p = qwen4_exp_qsa_layer_kernel_packed[
        PHASE_PREFILL_A,
        _LAYER_CORES,
        n_q,
        head_dim,
        rotary_dim,
        idx_heads,
        idx_dim,
        idx_rotary,
        ratio,
        TOP_K,
        norm_eps,
        idx_eps,
        hc_eps,
        scale,
        score_scale,
        ar_stage,
        0,
        FFN_W_MXFP6,
        lwf,
        idx_i8,
        kv_i8,
        False,
        kv_deferred,
    ]
    comptime kernel_b_p = qwen4_exp_qsa_layer_prefill_b_kernel_packed[
        _LAYER_CORES,
        n_q,
        head_dim,
        rotary_dim,
        idx_heads,
        idx_dim,
        idx_rotary,
        ratio,
        TOP_K,
        norm_eps,
        idx_eps,
        hc_eps,
        scale,
        score_scale,
        ar_stage,
        0,
        w_e,
        lwf,
    ]
    comptime kernel_c_p = qwen4_exp_qsa_layer_kernel_packed[
        PHASE_PREFILL_C,
        _LAYER_CORES,
        n_q,
        head_dim,
        rotary_dim,
        idx_heads,
        idx_dim,
        idx_rotary,
        ratio,
        TOP_K,
        norm_eps,
        idx_eps,
        hc_eps,
        scale,
        score_scale,
        ar_stage,
    ]
    var count = tokens * hidden
    # Passed to both reduces.
    var ar_balance = qwen4_exp_ar_balanced()
    var ar_slot = qwen4_exp_ar_slot_elems()
    if sp:
        # Sequence-parallel layer: the HC sites run on P rows between a
        # reduce-scatter and an allgather; the mixer and the MoE on all rows.
        var flag_i = _FLAG_I
        var a_pre = ints
        a_pre[flag_i] = ints[flag_i] | sp_hc_flags(True, False, rank)
        var a_mix = ints
        a_mix[flag_i] = ints[flag_i] | sp_hc_flags(False, False, rank)
        var b_pre = ints_b
        b_pre[flag_i] = ints_b[flag_i] | sp_hc_flags(True, False, rank)
        var b_moe = ints_b
        b_moe[flag_i] = ints_b[flag_i] | sp_hc_flags(False, False, rank)
        var c_sp = ints
        c_sp[flag_i] = ints[flag_i] | sp_hc_flags(False, sp_last, rank)
        var sa_x = HcSiteScratch(0, rows_cap, hidden, hc, lowrank).x
        var p_x = base.unsafe_offset(sa_x).unsafe_bitcast[NoneType]()
        var p_slice = base.unsafe_offset(sc.moe_out).unsafe_bitcast[NoneType]()
        _qsa_enqueue[kernel_a, kernel_a_p](
            ctx,
            all_ptrs,
            a_pre,
            rank,
            n_ranks,
            windowed,
            deltas,
            lengths,
            deferred,
        )
        qwen4_exp_sp_allgather(ctx, rank, n_ranks, p_x, p_slice, tokens, hidden)
        _qsa_enqueue[kernel_a, kernel_a_p](
            ctx,
            all_ptrs,
            a_mix,
            rank,
            n_ranks,
            windowed,
            deltas,
            lengths,
            deferred,
        )
        qwen4_exp_sp_reduce_scatter(
            ctx,
            rank,
            n_ranks,
            base.unsafe_offset(sc.ar_out).unsafe_bitcast[NoneType](),
            base.unsafe_offset(sc.r.attn_out).unsafe_bitcast[NoneType](),
            tokens,
            hidden,
        )
        _qsa_enqueue[kernel_b, kernel_b_p](
            ctx,
            all_ptrs,
            b_pre,
            rank,
            n_ranks,
            windowed,
            deltas,
            lengths,
            deferred,
        )
        qwen4_exp_sp_allgather(ctx, rank, n_ranks, p_x, p_slice, tokens, hidden)
        _qsa_enqueue[kernel_b, kernel_b_p](
            ctx,
            all_ptrs,
            b_moe,
            rank,
            n_ranks,
            windowed,
            deltas,
            lengths,
            deferred,
        )
        qwen4_exp_sp_reduce_scatter(
            ctx,
            rank,
            n_ranks,
            base.unsafe_offset(sc.moe_ar).unsafe_bitcast[NoneType](),
            p_slice,
            tokens,
            hidden,
        )
        _qsa_enqueue[kernel_c, kernel_c_p](
            ctx,
            all_ptrs,
            c_sp,
            rank,
            n_ranks,
            windowed,
            deltas,
            lengths,
            deferred,
        )
        if sp_last:
            # The head reads only row T-1, which the last rank owns: each rank
            # gathers `hc` rows of `hidden` (its slice's last row), the last
            # rank's block lands on out_hs row T-1, the rest on rows T-n..T-2...
            var row_bytes = hc * hidden * 2
            var dst = (
                all_ptrs[0]
                .unsafe_bitcast[UInt8]()
                .unsafe_offset((tokens - n_ranks) * row_bytes)
                .unsafe_bitcast[NoneType]()
            )
            qwen4_exp_sp_allgather(
                ctx,
                rank,
                n_ranks,
                dst,
                base.unsafe_offset(sc.total).unsafe_bitcast[NoneType](),
                hc * n_ranks,
                hidden,
            )
        _ = arena^
        return
    _qsa_enqueue[kernel_a, kernel_a_p](
        ctx,
        all_ptrs,
        ints,
        rank,
        n_ranks,
        windowed,
        deltas,
        lengths,
        deferred,
    )
    comptime if _dbg_stage[ar_stage] != 0:
        _ = arena^
        return
    qwen4_exp_allreduce_2stage[_AR_DTYPE](
        ctx,
        UInt32(rank),
        UInt32(n_ranks),
        base.unsafe_offset(sc.r.attn_out).unsafe_bitcast[NoneType](),
        base.unsafe_offset(sc.ar_out).unsafe_bitcast[NoneType](),
        count,
        ar_slot,
        rows_cap * hidden,
        ar_balance,
    )
    _qsa_enqueue[kernel_b, kernel_b_p](
        ctx,
        all_ptrs,
        ints_b,
        rank,
        n_ranks,
        windowed,
        deltas,
        lengths,
        deferred,
    )
    comptime if ar_stage == 5:
        _ = arena^
        return
    comptime if ar_stage != 2:
        qwen4_exp_allreduce_2stage[_AR_DTYPE](
            ctx,
            UInt32(rank),
            UInt32(n_ranks),
            base.unsafe_offset(sc.moe_out).unsafe_bitcast[NoneType](),
            base.unsafe_offset(sc.moe_ar).unsafe_bitcast[NoneType](),
            count,
            ar_slot,
            rows_cap * hidden,
            ar_balance,
        )
    _qsa_enqueue[kernel_c, kernel_c_p](
        ctx,
        all_ptrs,
        ints,
        rank,
        n_ranks,
        windowed,
        deltas,
        lengths,
        deferred,
    )
    _ = arena^


@always_inline
def _p(t: Some[Tensor]) -> Pointer[NoneType, MutUnsafeAnyOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType]()
    )


@always_inline
def _pm(t: Some[Tensor]) -> Pointer[NoneType, MutUnsafeAnyOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType]()
    )


@always_inline
def _po(t: Some[Tensor]) -> Pointer[NoneType, MutUnsafeAnyOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType]()
    )


@extensibility.register("qwen4_exp.qsa_layer", DRAGONFLY)
struct Qwen4ExpQsaLayer:
    """One device's QSA decoder layer as one launch; see the module docstring.
    """

    @staticmethod
    def execute[
        n_q: Int,
        head_dim: Int,
        rotary_dim: Int,
        idx_heads: Int,
        idx_dim: Int,
        idx_rotary: Int,
        ratio: Int,
        top_k: Int,
        max_blocks: Int,
        moe_dim: Int,
        scale: Float32,
        score_scale: Float32,
        norm_eps: Float32 = 1e-6,
        idx_eps: Float32 = 1e-6,
        hc_eps: Float32 = 1e-6,
        rank_id: Int = 0,
        num_ranks: Int = 2,
        ar_stage: Int = 1,
        moe_impl: Int = 0,
        shared_dim_param: Int = 0,
        w_fmt: Int = 0,
        lowrank_param: Int = 0,
        dense_dtype: DType = (
            DType.uint8 if (w_fmt & WF_DENSE_MX8) != 0 else DType.float16
        ),
        shared_dtype: DType = (
            DType.uint8 if (w_fmt & WF_SHARED_MX8)
            != 0 else (DType.uint16 if moe_impl == 1 else DType.float16)
        ),
        expert_dtype: DType = (
            DType.uint8 if (w_fmt & WF_EXPERT_MX4) != 0 else DType.uint16
        ),
        hca_flags: Int = 0,
        sp_last: Int = 0,
        sp_hc: Int = 0,
        map_kv: Int = 0,
        rope_window: Int = 0,
        kv_deferred: Int = 0,
    ](
        out_hs: Some[Output & Tensor],
        hs: Some[Input & Tensor],
        hc_norm: Some[Input & Tensor],
        hc_down: Some[Input & Tensor],
        hc_up: Some[Input & Tensor],
        hc_inject: Some[Input & Tensor],
        q_proj: Some[Input & Tensor],
        k_proj: Some[Input & Tensor],
        v_proj: Some[Input & Tensor],
        q_norm: Some[Input & Tensor],
        k_norm: Some[Input & Tensor],
        freqs: Some[Input & Tensor],
        idx_qk_proj: Some[Input & Tensor],
        idx_q_norm: Some[Input & Tensor],
        idx_k_norm: Some[Input & Tensor],
        idx_rotary_table: Some[Input & Tensor],
        o_proj: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        idx_blocks: Some[MutableInput & Tensor],
        idx_lookup_table: Some[Input & Tensor],
        idx_cache_lengths: Some[Input & Tensor],
        layer_idx: UInt32,
        input_row_offsets: Some[Input & Tensor],
        query_positions: Some[Input & Tensor],
        key_counts: Some[Input & Tensor],
        pooled_keys: Some[MutableInput & Tensor],
        pool_rows: Some[Input & Tensor],
        mb_norm: Some[Input & Tensor],
        mb_down: Some[Input & Tensor],
        mb_up: Some[Input & Tensor],
        mb_inject: Some[Input & Tensor],
        router_w: Some[Input & Tensor],
        shared_gate: Some[Input & Tensor],
        shared_up: Some[Input & Tensor],
        shared_down: Some[Input & Tensor],
        shared_scale: Some[Input & Tensor],
        experts_gate_up: Some[Input & Tensor],
        experts_down: Some[Input & Tensor],
        shared_gate_up: Some[Input & Tensor],
        next_hca_down: Some[Input & Tensor],
        rope_base: Some[Input & Tensor],
        idx_scales: Some[MutableInput & Tensor],
        h_cache_lengths: Some[Input & Tensor],
        h_kv_lookup_table: Some[Input & Tensor],
        h_idx_cache_lengths: Some[Input & Tensor],
        h_idx_lookup_table: Some[Input & Tensor],
        h_row_offsets: Some[Input & Tensor],
        h_pool_rows: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.qsa_layer"
        comptime assert (
            map_kv != 0 or rope_window == 0
        ), "rope_window needs map_kv: the windows are built under it"
        comptime assert conforms_to(type_of(out_hs), TileTensorable)
        comptime assert conforms_to(type_of(hs), TileTensorable)
        comptime assert conforms_to(type_of(hc_norm), TileTensorable)
        comptime assert conforms_to(type_of(hc_down), TileTensorable)
        comptime assert conforms_to(type_of(hc_up), TileTensorable)
        comptime assert conforms_to(type_of(hc_inject), TileTensorable)
        comptime assert conforms_to(type_of(q_proj), TileTensorable)
        comptime assert conforms_to(type_of(k_proj), TileTensorable)
        comptime assert conforms_to(type_of(v_proj), TileTensorable)
        comptime assert conforms_to(type_of(q_norm), TileTensorable)
        comptime assert conforms_to(type_of(k_norm), TileTensorable)
        comptime assert conforms_to(type_of(freqs), TileTensorable)
        comptime assert conforms_to(type_of(idx_qk_proj), TileTensorable)
        comptime assert conforms_to(type_of(idx_q_norm), TileTensorable)
        comptime assert conforms_to(type_of(idx_k_norm), TileTensorable)
        comptime assert conforms_to(type_of(idx_rotary_table), TileTensorable)
        comptime assert conforms_to(type_of(o_proj), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(idx_blocks), TileTensorable)
        comptime assert conforms_to(type_of(idx_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(idx_cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(query_positions), TileTensorable)
        comptime assert conforms_to(type_of(key_counts), TileTensorable)
        comptime assert conforms_to(type_of(pooled_keys), TileTensorable)
        comptime assert conforms_to(type_of(pool_rows), TileTensorable)
        comptime assert conforms_to(type_of(mb_norm), TileTensorable)
        comptime assert conforms_to(type_of(mb_down), TileTensorable)
        comptime assert conforms_to(type_of(mb_up), TileTensorable)
        comptime assert conforms_to(type_of(mb_inject), TileTensorable)
        comptime assert conforms_to(type_of(router_w), TileTensorable)
        comptime assert conforms_to(type_of(shared_gate), TileTensorable)
        comptime assert conforms_to(type_of(shared_up), TileTensorable)
        comptime assert conforms_to(type_of(shared_down), TileTensorable)
        comptime assert conforms_to(type_of(shared_scale), TileTensorable)
        comptime assert conforms_to(type_of(experts_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(experts_down), TileTensorable)
        comptime assert conforms_to(type_of(shared_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(next_hca_down), TileTensorable)
        comptime assert conforms_to(type_of(rope_base), TileTensorable)
        comptime assert conforms_to(type_of(idx_scales), TileTensorable)
        comptime assert conforms_to(type_of(h_cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(h_kv_lookup_table), TileTensorable)
        comptime assert conforms_to(
            type_of(h_idx_cache_lengths), TileTensorable
        )
        comptime assert conforms_to(type_of(h_idx_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(h_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(h_pool_rows), TileTensorable)
        comptime assert type_of(out_hs).dtype == DType.float16
        comptime assert type_of(out_hs).rank == 2
        comptime assert type_of(hs).dtype == DType.float16
        comptime assert type_of(hs).rank == 2
        comptime assert type_of(hc_norm).dtype == DType.float16
        comptime assert type_of(hc_norm).rank == 1
        comptime assert type_of(hc_down).dtype == dense_dtype
        comptime assert type_of(hc_down).rank == 2
        comptime assert type_of(hc_up).dtype == dense_dtype
        comptime assert type_of(hc_up).rank == 2
        comptime assert type_of(hc_inject).dtype == DType.float16
        comptime assert type_of(hc_inject).rank == 2
        comptime assert type_of(q_proj).dtype == dense_dtype
        comptime assert type_of(q_proj).rank == 2
        comptime assert type_of(k_proj).dtype == dense_dtype
        comptime assert type_of(k_proj).rank == 2
        comptime assert type_of(v_proj).dtype == dense_dtype
        comptime assert type_of(v_proj).rank == 2
        comptime assert type_of(q_norm).dtype == DType.float16
        comptime assert type_of(q_norm).rank == 1
        comptime assert type_of(k_norm).dtype == DType.float16
        comptime assert type_of(k_norm).rank == 1
        comptime assert type_of(freqs).dtype == DType.float16
        comptime assert type_of(freqs).rank == 2
        comptime assert type_of(idx_qk_proj).dtype == dense_dtype
        comptime assert type_of(idx_qk_proj).rank == 2
        comptime assert type_of(idx_q_norm).dtype == DType.float16
        comptime assert type_of(idx_q_norm).rank == 1
        comptime assert type_of(idx_k_norm).dtype == DType.float16
        comptime assert type_of(idx_k_norm).rank == 1
        comptime assert type_of(idx_rotary_table).dtype == DType.float16
        comptime assert type_of(idx_rotary_table).rank == 2
        comptime assert type_of(o_proj).dtype == dense_dtype
        comptime assert type_of(o_proj).rank == 2
        comptime kv_i8 = type_of(kv_blocks).dtype == DType.int8
        comptime assert (
            type_of(kv_blocks).dtype == DType.float16 or kv_i8
        ), "qwen4_exp.qsa_layer: kv_blocks must be fp16 or int8"
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(cache_lengths).dtype == DType.uint32
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime idx_i8 = type_of(idx_blocks).dtype == DType.int8
        comptime assert (
            type_of(idx_blocks).dtype == DType.float16 or idx_i8
        ), "qwen4_exp.qsa_layer: idx_blocks must be fp16 or int8"
        comptime assert type_of(idx_blocks).rank == 6
        comptime assert type_of(idx_scales).dtype == DType.float16
        comptime assert type_of(idx_lookup_table).dtype == DType.uint32
        comptime assert type_of(idx_lookup_table).rank == 2
        comptime assert type_of(idx_cache_lengths).dtype == DType.uint32
        comptime assert type_of(idx_cache_lengths).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(query_positions).dtype == DType.int32
        comptime assert type_of(query_positions).rank == 1
        comptime assert type_of(key_counts).dtype == DType.int32
        comptime assert type_of(key_counts).rank == 1
        comptime assert type_of(pooled_keys).dtype == DType.float16
        comptime assert type_of(pooled_keys).rank == 3
        comptime assert type_of(pool_rows).dtype == DType.uint32
        comptime assert type_of(pool_rows).rank == 1
        comptime assert type_of(mb_norm).dtype == DType.float16
        comptime assert type_of(mb_norm).rank == 1
        comptime assert type_of(mb_down).dtype == dense_dtype
        comptime assert type_of(mb_down).rank == 2
        comptime assert type_of(mb_up).dtype == dense_dtype
        comptime assert type_of(mb_up).rank == 2
        comptime assert type_of(mb_inject).dtype == DType.float16
        comptime assert type_of(mb_inject).rank == 2
        comptime assert type_of(router_w).dtype == DType.float16
        comptime assert type_of(router_w).rank == 2
        comptime assert type_of(shared_gate).dtype == shared_dtype
        comptime assert type_of(shared_gate).rank == 2
        comptime assert type_of(shared_up).dtype == shared_dtype
        comptime assert type_of(shared_up).rank == 2
        comptime assert type_of(shared_down).dtype == shared_dtype
        comptime assert type_of(shared_down).rank == 2
        comptime assert type_of(shared_scale).dtype == DType.float16
        comptime assert type_of(shared_scale).rank == 2
        comptime assert type_of(experts_gate_up).dtype == expert_dtype
        comptime assert type_of(experts_gate_up).rank == 3
        comptime assert type_of(experts_down).dtype == expert_dtype
        comptime assert type_of(experts_down).rank == 3
        comptime assert type_of(shared_gate_up).dtype == shared_dtype
        comptime assert type_of(shared_gate_up).rank == 2
        comptime assert type_of(next_hca_down).dtype == dense_dtype
        comptime assert type_of(next_hca_down).rank == 2
        comptime assert type_of(rope_base).dtype == DType.int32
        comptime assert type_of(rope_base).rank == 1
        comptime assert type_of(h_cache_lengths).dtype == DType.uint32
        comptime assert type_of(h_kv_lookup_table).dtype == DType.uint32
        comptime assert type_of(h_idx_cache_lengths).dtype == DType.uint32
        comptime assert type_of(h_idx_lookup_table).dtype == DType.uint32
        comptime assert type_of(h_row_offsets).dtype == DType.uint32
        comptime assert type_of(h_pool_rows).dtype == DType.uint32
        comptime if idx_i8:
            comptime assert type_of(idx_scales).rank == 6
        comptime assert (
            hca_flags >= 0 and hca_flags <= 3
        ), "qwen4_exp.qsa_layer: hca_flags holds two bits"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            n_q > 0 and top_k > 0 and moe_dim > 0
        ), "qwen4_exp.qsa_layer: n_q, top_k and moe_dim must be positive"
        comptime assert (
            moe_impl == 0 or shared_dim_param > 0
        ), "qwen4_exp.qsa_layer: moe_impl=1 needs shared_dim_param"
        comptime assert w_fmt >= 0 and w_fmt <= 7, (
            "qwen4_exp.qsa_layer: w_fmt holds three bits (dense, experts,"
            " shared)"
        )
        comptime assert (
            w_fmt & WF_DENSE_MX8
        ) == 0 or lowrank_param > 0, (
            "qwen4_exp.qsa_layer: w_fmt bit 0 needs lowrank_param"
        )
        comptime assert (
            w_fmt & WF_SHARED_MX8
        ) == 0 or shared_dim_param > 0, (
            "qwen4_exp.qsa_layer: w_fmt bit 2 needs shared_dim_param"
        )
        comptime dense_mx = (w_fmt & WF_DENSE_MX8) != 0
        comptime shared_mx8 = (w_fmt & WF_SHARED_MX8) != 0
        comptime expert_bytes = 1 if (w_fmt & WF_EXPERT_MX4) != 0 else 2
        comptime w_e = (
            FFN_W_MXFP4 if (w_fmt & WF_EXPERT_MX4) != 0 else FFN_W_MXFP6
        )
        var tokens = Int(hs.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if tokens == 0:
            return
        var hc = Int(hc_inject.shape()[0].value())
        var hidden = Int(hs.shape()[1].value()) // hc
        var batch = Int(cache_lengths.shape()[0].value())
        var E = Int(router_w.shape()[0].value())
        var lowrank = lowrank_param if dense_mx else Int(
            hc_down.shape()[0].value()
        )
        # The packed MXFP6 grid's leading dim is a tile count, not
        # `shared_dim` itself -- see `gdn_layer.mojo`'s identical comment.
        var shared_dim = shared_dim_param if (
            moe_impl == 1 or shared_mx8
        ) else Int(shared_gate.shape()[0].value())
        if tokens > 8192 or tokens < 1:
            raise Error(name, ": tokens must be in 1..8192")
        if Int(input_row_offsets.shape()[0].value()) != batch + 1:
            raise Error(name, ": input_row_offsets must be [batch + 1]")
        if Int(rope_base.shape()[0].value()) != batch:
            raise Error(name, ": rope_base must be [batch]")
        if Int(query_positions.shape()[0].value()) != tokens:
            raise Error(name, ": query_positions must be [T]")
        # The pool's row width is the state region's (sized by the serving
        # config) and may exceed this op's max_blocks when the memory plan
        # clamped max_seq_len below it; the kernels take it as the stride.
        if (
            Int(pooled_keys.shape()[1].value()) < max_blocks
            or Int(pooled_keys.shape()[2].value()) != idx_dim
            or Int(pool_rows.shape()[0].value()) != batch
        ):
            raise Error(
                name,
                ": pooled_keys must be [rows, >= max_blocks, idx_dim] and",
                " pool_rows [batch]",
            )
        comptime if idx_i8:
            # One plane of int8 codes, and scales of `mxint8_block` elements
            # on the same page ids; a block of keys never straddles a page.
            comptime nblk = idx_dim // mxint8_block[idx_dim]()
            if (
                Int(idx_blocks.shape()[1].value()) != 1
                or Int(idx_blocks.shape()[5].value()) != idx_dim
                or Int(idx_scales.shape()[1].value()) != 1
                or Int(idx_scales.shape()[2].value())
                != Int(idx_blocks.shape()[2].value())
                or Int(idx_scales.shape()[3].value())
                != Int(idx_blocks.shape()[3].value())
                or Int(idx_scales.shape()[5].value()) != nblk
                or Int(idx_blocks.shape()[3].value()) % ratio != 0
            ):
                raise Error(
                    name,
                    ": an int8 index cache is [pages, 1, layers, page, 1,",
                    " idx_dim] with scales [pages, 1, layers, page, 1,",
                    " idx_dim / mxint8_block] and page % ratio == 0",
                )
        comptime if kv_i8:
            # Two planes (K, V) of fused rows: a token's int8 codes, then its
            # fp16 scales.
            if (
                Int(kv_blocks.shape()[1].value()) != 2
                or Int(kv_blocks.shape()[4].value()) != 1
                or Int(kv_blocks.shape()[5].value())
                != mxint8_row_stride[head_dim]()
            ):
                raise Error(
                    name,
                    ": an int8 main cache is [pages, 2, layers, page, 1,",
                    " mxint8_row_stride(head_dim)]",
                )
        if num_ranks < 2:
            raise Error(name, ": needs at least two ranks, got ", num_ranks)
        _ar_require_pow2[name](num_ranks)
        if hidden % 64 != 0 or lowrank % 64 != 0:
            raise Error(name, ": hidden and lowrank must be multiples of 64")
        if Int(next_hca_down.shape()[0].value()) != Int(
            hc_down.shape()[0].value()
        ) or Int(next_hca_down.shape()[1].value()) != Int(
            hc_down.shape()[1].value()
        ):
            raise Error(name, ": next_hca_down must match hc_down's shape")
        if (
            Int(hs.shape()[1].value()) != hc * hidden
            or Int(out_hs.shape()[0].value()) != tokens
            or Int(out_hs.shape()[1].value()) != hc * hidden
        ):
            raise Error(name, ": out_hs must match hs [T, hc * hidden]")
        comptime if dense_mx:
            check_mx8_grid(
                name,
                "hc_down",
                Int(hc_down.shape()[0].value()),
                Int(hc_down.shape()[1].value()),
                lowrank,
                hc * hidden,
            )
            check_mx8_grid(
                name,
                "hc_up",
                Int(hc_up.shape()[0].value()),
                Int(hc_up.shape()[1].value()),
                hc * hidden,
                lowrank,
            )
            check_mx8_grid(
                name,
                "mb_down",
                Int(mb_down.shape()[0].value()),
                Int(mb_down.shape()[1].value()),
                lowrank,
                hc * hidden,
            )
            check_mx8_grid(
                name,
                "mb_up",
                Int(mb_up.shape()[0].value()),
                Int(mb_up.shape()[1].value()),
                hc * hidden,
                lowrank,
            )
            check_mx8_grid(
                name,
                "q_proj",
                Int(q_proj.shape()[0].value()),
                Int(q_proj.shape()[1].value()),
                2 * n_q * head_dim,
                hidden,
            )
            check_mx8_grid(
                name,
                "k_proj",
                Int(k_proj.shape()[0].value()),
                Int(k_proj.shape()[1].value()),
                head_dim,
                hidden,
            )
            check_mx8_grid(
                name,
                "v_proj",
                Int(v_proj.shape()[0].value()),
                Int(v_proj.shape()[1].value()),
                head_dim,
                hidden,
            )
            check_mx8_grid(
                name,
                "idx_qk_proj",
                Int(idx_qk_proj.shape()[0].value()),
                Int(idx_qk_proj.shape()[1].value()),
                (idx_heads + 1) * idx_dim,
                hidden,
            )
            check_mx8_grid(
                name,
                "o_proj",
                Int(o_proj.shape()[0].value()),
                Int(o_proj.shape()[1].value()),
                hidden,
                n_q * head_dim,
            )
        else:
            if (
                Int(q_proj.shape()[0].value()) != 2 * n_q * head_dim
                or Int(k_proj.shape()[0].value()) != head_dim
                or Int(v_proj.shape()[0].value()) != head_dim
                or Int(idx_qk_proj.shape()[0].value())
                != (idx_heads + 1) * idx_dim
                or Int(o_proj.shape()[0].value()) != hidden
                or Int(o_proj.shape()[1].value()) != n_q * head_dim
            ):
                raise Error(name, ": the attention projections do not fit")
        # The row cap and the collective's slot cap are the decode launch's;
        # prefill checks the same shapes at one row.
        var decode = tokens == batch and tokens <= QWEN4_EXP_MOE_MAX_ROWS
        check_moe_half[
            name,
            top_k,
            moe_impl == 1,
            shared_mx8=shared_mx8,
            w_e=w_e,
            router_prefetched=moe_impl == 1,
            shared_resident=moe_impl == 1 and shared_mx8,
        ](
            tokens if decode else 1,
            hidden,
            E,
            moe_dim,
            shared_dim,
            E,
            Int(router_w.shape()[1].value()),
            (
                Int(shared_gate.shape()[0].value()),
                Int(shared_gate.shape()[1].value()),
            ),
            (
                Int(shared_up.shape()[0].value()),
                Int(shared_up.shape()[1].value()),
            ),
            (
                Int(shared_down.shape()[0].value()),
                Int(shared_down.shape()[1].value()),
            ),
            (
                Int(shared_scale.shape()[0].value()),
                Int(shared_scale.shape()[1].value()),
            ),
            Int(experts_gate_up.shape()[0].value())
            * Int(experts_gate_up.shape()[1].value())
            * Int(experts_gate_up.shape()[2].value())
            * expert_bytes,
            Int(experts_down.shape()[0].value())
            * Int(experts_down.shape()[1].value())
            * Int(experts_down.shape()[2].value())
            * expert_bytes,
            Int(experts_gate_up.shape()[0].value()),
            Int(experts_down.shape()[0].value()),
            num_ranks,
        )
        # An MXFP8 shared expert's gate operand already stacks gate then up
        # (`moe_shared_gu8`) and is the combined grid itself: the combined
        # operand is not read.
        comptime if moe_impl == 1 and not shared_mx8:
            if Int(shared_gate_up.shape()[0].value()) != 2 * Int(
                shared_gate.shape()[0].value()
            ) or Int(shared_gate_up.shape()[1].value()) != Int(
                shared_gate.shape()[1].value()
            ):
                raise Error(
                    name,
                    (
                        ": shared_gate_up must be shared_gate and shared_up"
                        " concatenated (2x the tile rows, same columns)"
                    ),
                )
        var windows = KvWindows.whole()
        var launch_keys = 0
        comptime if map_kv != 0:
            if (
                Int(h_cache_lengths.shape()[0].value()) != batch
                or Int(h_idx_cache_lengths.shape()[0].value()) != batch
                or Int(h_row_offsets.shape()[0].value()) != batch + 1
                or Int(h_pool_rows.shape()[0].value()) != batch
                or Int(h_kv_lookup_table.shape()[1].value())
                != Int(kv_lookup_table.shape()[1].value())
                or Int(h_idx_lookup_table.shape()[1].value())
                != Int(idx_lookup_table.shape()[1].value())
            ):
                raise Error(
                    name,
                    ": map_kv needs the host copies of the lengths,",
                    " lookup tables, row offsets and pool rows",
                )
            var scales_view = (0, 0)
            comptime if idx_i8:
                scales_view = (
                    Int(idx_scales.shape()[0].value()),
                    Int(idx_scales.shape()[1].value())
                    * Int(idx_scales.shape()[2].value())
                    * Int(idx_scales.shape()[3].value())
                    * Int(idx_scales.shape()[4].value())
                    * Int(idx_scales.shape()[5].value())
                    * 2,
                )
            var h_lens = _p(h_cache_lengths).unsafe_bitcast[UInt32]()
            var h_offs = _p(h_row_offsets).unsafe_bitcast[UInt32]()
            var h_ilens = _p(h_idx_cache_lengths).unsafe_bitcast[UInt32]()
            launch_keys = _launch_keys(h_lens, h_offs, batch)
            windows = _qsa_windows[idx_i8](
                ctx,
                name,
                _pm(kv_blocks),
                _pm(idx_blocks),
                _pm(idx_scales),
                _pm(pooled_keys),
                _p(h_kv_lookup_table).unsafe_bitcast[UInt32](),
                h_lens,
                _p(h_idx_lookup_table).unsafe_bitcast[UInt32](),
                h_ilens,
                h_offs,
                _p(h_pool_rows).unsafe_bitcast[UInt32](),
                batch,
                Int(kv_lookup_table.shape()[1].value()),
                Int(idx_lookup_table.shape()[1].value()),
                (
                    Int(kv_blocks.shape()[0].value()),
                    Int(kv_blocks.shape()[3].value()),
                    Int(kv_blocks.shape()[1].value())
                    * Int(kv_blocks.shape()[2].value())
                    * Int(kv_blocks.shape()[3].value())
                    * Int(kv_blocks.shape()[4].value())
                    * Int(kv_blocks.shape()[5].value())
                    * (1 if kv_i8 else 2),
                ),
                (
                    Int(idx_blocks.shape()[0].value()),
                    Int(idx_blocks.shape()[3].value()),
                    Int(idx_blocks.shape()[1].value())
                    * Int(idx_blocks.shape()[2].value())
                    * Int(idx_blocks.shape()[3].value())
                    * Int(idx_blocks.shape()[4].value())
                    * Int(idx_blocks.shape()[5].value())
                    * (1 if idx_i8 else 2),
                ),
                scales_view,
                (
                    Int(pooled_keys.shape()[0].value()),
                    Int(pooled_keys.shape()[1].value())
                    * Int(pooled_keys.shape()[2].value())
                    * 2,
                ),
            )
            comptime if rope_window != 0:
                windows = _qsa_rope_windows(
                    ctx,
                    name,
                    windows,
                    _pm(freqs),
                    _pm(idx_rotary_table),
                    launch_keys,
                    (
                        Int(freqs.shape()[0].value()),
                        Int(freqs.shape()[1].value()) * 2,
                    ),
                    (
                        Int(idx_rotary_table.shape()[0].value()),
                        Int(idx_rotary_table.shape()[1].value()) * 2,
                    ),
                )
        var scales_elems = 0
        comptime if idx_i8:
            scales_elems = (
                Int(idx_scales.shape()[0].value())
                * Int(idx_scales.shape()[1].value())
                * Int(idx_scales.shape()[2].value())
                * Int(idx_scales.shape()[3].value())
                * Int(idx_scales.shape()[4].value())
                * Int(idx_scales.shape()[5].value())
            )
        _qsa_layer_launch[
            n_q,
            head_dim,
            rotary_dim,
            idx_heads,
            idx_dim,
            idx_rotary,
            ratio,
            top_k,
            norm_eps,
            idx_eps,
            hc_eps,
            scale,
            score_scale,
            ar_stage,
            moe_impl,
            w_e=w_e,
            lwf=w_fmt & (WF_DENSE_MX8 | WF_SHARED_MX8),
            sp_last=sp_last != 0,
            sp_hc=sp_hc != 0,
            idx_i8=idx_i8,
            kv_i8=kv_i8,
            map_kv=map_kv,
            kv_deferred=kv_deferred != 0,
        ](
            ctx,
            StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR](
                _po(out_hs),
                _p(hs),
                _p(hs),
                _p(hc_norm),
                _p(hc_down),
                _p(hc_up),
                _p(hc_inject),
                _p(q_proj),
                _p(k_proj),
                _p(v_proj),
                _p(q_norm),
                _p(k_norm),
                _p(freqs),
                _p(idx_qk_proj),
                _p(idx_q_norm),
                _p(idx_k_norm),
                _p(idx_rotary_table),
                _p(o_proj),
                _pm(kv_blocks),
                _p(cache_lengths),
                _p(kv_lookup_table),
                _pm(idx_blocks),
                _p(idx_lookup_table),
                _p(idx_cache_lengths),
                _p(input_row_offsets),
                _p(query_positions),
                _p(key_counts),
                _pm(pooled_keys),
                _p(pool_rows),
                _p(mb_norm),
                _p(mb_down),
                _p(mb_up),
                _p(mb_inject),
                _p(router_w),
                _p(shared_gate),
                _p(shared_up),
                _p(shared_down),
                _p(shared_scale),
                _p(experts_gate_up),
                _p(experts_down),
                _p(shared_gate_up),
                _p(next_hca_down),
                _p(rope_base),
                _pm(idx_scales),
            ),
            hidden,
            hc,
            lowrank,
            E,
            moe_dim,
            shared_dim,
            max_blocks,
            Int(kv_blocks.shape()[3].value()),
            Int(kv_lookup_table.shape()[1].value()),
            Int(kv_blocks.shape()[2].value()),
            Int(idx_blocks.shape()[3].value()),
            Int(idx_lookup_table.shape()[1].value()),
            Int(idx_blocks.shape()[2].value()),
            Int(layer_idx),
            rank_id,
            num_ranks,
            tokens,
            batch,
            hca_flags,
            Int(pooled_keys.shape()[1].value()),
            windows,
            launch_keys,
            deferred_units(
                Int(kv_blocks.shape()[0].value())
                * Int(kv_blocks.shape()[1].value())
                * Int(kv_blocks.shape()[2].value())
                * Int(kv_blocks.shape()[3].value())
                * Int(kv_blocks.shape()[4].value())
                * Int(kv_blocks.shape()[5].value())
            ),
            deferred_units(
                Int(idx_blocks.shape()[0].value())
                * Int(idx_blocks.shape()[1].value())
                * Int(idx_blocks.shape()[2].value())
                * Int(idx_blocks.shape()[3].value())
                * Int(idx_blocks.shape()[4].value())
                * Int(idx_blocks.shape()[5].value())
                * (1 if idx_i8 else 2)
            ),
            deferred_units(scales_elems),
            deferred_units(
                Int(pooled_keys.shape()[0].value())
                * Int(pooled_keys.shape()[1].value())
                * Int(pooled_keys.shape()[2].value())
            ),
        )
