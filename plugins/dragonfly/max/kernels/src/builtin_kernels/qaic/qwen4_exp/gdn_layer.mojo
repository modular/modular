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
"""`qwen4_exp.gdn_layer`: one device's share of a qwen4_exp Gated DeltaNet
decoder layer (hyper-connection site A, the mixer, hyper-connection site B,
the MoE, both allreduces) as one custom op."""

import extensibility
from extensibility import (
    Input,
    MutableInput,
    Output,
    Tensor,
    TileTensorable,
)

from std.math import align_up, ceildiv
from std.utils import StaticTuple

from max.gpu.host import DeviceContext
from qaic_max.dma import DMAOps
from qaic_max.target import npu_core_idx, npu_num_cores, npu_thread_idx

from .._device import DRAGONFLY
from ..glm53.layer_common import (
    F16Ptr,
    F32Ptr,
    Scratch,
    U8Ptr,
    U32Ptr,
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
    ST_GL_AR,
    ST_GL_BAR_HC_A_WRITE,
    ST_GL_BAR_LOAD,
    ST_GL_BAR_MOE,
    ST_GL_BAR_PROJ,
    ST_GL_BAR_T4,
    ST_GL_CONV,
    ST_GL_GEMV_AB,
    ST_GL_GEMV_OUT,
    ST_GL_GEMV_QKV,
    ST_GL_GEMV_Z,
    ST_GL_HC_A_NORM,
    ST_GL_HC_A_READ,
    ST_GL_HC_A_WRITE,
    ST_GL_HC_B_NORM,
    ST_GL_HC_B_READ,
    ST_GL_HC_B_WRITE,
    ST_GL_LOAD,
    ST_GL_NEXT_HCA_WAIT,
    ST_GL_PREFETCH_WAIT,
    ST_GL_PREP,
    ST_GL_RECUR,
    ST_GL_STAGE_X,
    ST_GL_STORE,
    ST_QE_AR,
    glm53_stamp,
    glm53_stamp_close,
    glm53_stamp_open,
)
from ..ffn_mega_moe.ffn_layer_gemv import (
    FFN_W_MXFP4,
    FFN_W_MXFP6,
    FFN_W_MXFP8,
)
from ..matmul.matmul_multi import (
    MultiSegs,
    matmul_hmx_multi_stage,
)
from ..qshmem_allreduce import _ar_require_pow2
from ..kv_cache.deferred import KV_MAP_GRANULE_BUDGET
from ..state_space.conv1d import (
    _gated_delta_conv1d_kernel,
    conv_pool_channels,
)
from ..state_space.decode_core import (
    _col_plan,
    DECODE_CORE_KERNEL_SIZE,
    _stage_conv_cols,
    _stage_gated_norm_rows,
    _stage_load_cols,
    _stage_prep_cols,
    _stage_recurrence_cols,
    _stage_store_cols,
    _stage_store_windows_cols,
    _window_floats,
    decode_core_cols_bounds,
    decode_core_cols_vtcm_bytes,
)
from ..state_space.decode_core2 import (
    _col_plan2,
    _prefetch_cols2,
    _stage_conv_cols2,
    _stage_load_cols2,
    _stage_prep_cols2,
    _stage_recurrence_cols2,
    _stage_store_cols2,
    _stage_store_state_cols2,
    decode_core2_resident_bytes,
)
from ..state_space.deferred_state import (
    NoRegionMap,
    RegionMap,
    StateMap,
    deferred_pool,
    deferred_units,
)
from ..state_space.gdn_chunk import (
    gdn_chunk_body,
    gdn_chunk_shared_body,
    gdn_chunk_shared_layout,
)
from ..utils import DRAGONFLY_NUM_CORES, global_barrier
from .ar_2stage import (
    qwen4_exp_allreduce_2stage,
    qwen4_exp_ar_balanced,
    qwen4_exp_ar_slot_elems,
)
from .gdn_prefill_stages import _gdn_prefill_gates_stage, gdn_gated_norm_body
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
    _gemv_pair_prestaged,
    _gemv_rows_prestaged,
    _stage_x,
    _x_slot,
    DRAGONFLY_HC_READ_FUSED,
    check_mx8_grid,
    hc_down_prefetch_begin,
    hc_down_prefetch_wait,
    hc_prefill_b_scratch_bytes,
    hc_read_decode_body,
    hc_read_prefill_body,
    hc_write_body,
    qwen4_exp_allreduce_begin,
    qwen4_exp_allreduce_end,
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
from .launch_slice import (
    QWEN4_EXP_PACK_LAYERS,
    enqueue_layer_extents,
    pools_fit_whole,
    row_window,
    window_slot,
    windows_shrink_map,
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
    prefetch_shared_gate_up_begin,
    prefetch_shared_gate_up_wait,
    QWEN4_EXP_MOE_MAX_ROWS,
    qwen4_exp_moe_max_rows,
    qwen4_exp_write_row_ids,
)
from .moe_prefill import (
    MOE_PREFILL_MEGA_BIT,
    MOE_PREFILL_ROLES_BIT,
    MOE_PREFILL_V2_BIT,
    moe_prefill_mega_flags,
    moe_prefill_v2_flags,
    qwen4_exp_moe_prefill_body,
    qwen4_exp_moe_prefill_bytes,
    qwen4_exp_moe_prefill_mega_body,
    qwen_mega_plan,
)
from .decode_dispatch import (
    ARM_HMX,
    HVX_GROUP_ROWS,
    STAGE_HC,
    STAGE_OUT_PROJ,
    STAGE_QKVZ,
    any_hmx_arm,
    dense_arm,
    decode_hmx_mx8,
    decode_hmx_qkvz,
    hc_read_decode_hmx,
)
from .vtcm_map import (
    HCB_DOWN_SLOT,
    HCB_DOWN_SLOT_BYTES,
    NEXT_HCA_DOWN_SLOT,
    RESIDENT_BASE,
    ROUTER_SLOT_BYTES,
    WIN_SLOT,
    WIN_SLOT_BYTES,
    resident_slot,
)

comptime _LAYER_CORES: Int = DRAGONFLY_NUM_CORES
comptime _NPTR: Int = 34
"""Pointer arguments of every kernel here, in signature order."""
comptime _NINT: Int = 13
comptime _ARENA_PTR: Int = 2
"""The slot the launcher fills with the arena."""
comptime _HEAD_DIM: Int = 128
comptime _MAX_FORWARD_TOKENS: Int = 8192
"""Most tokens one prefill launch takes (`serving_config.MAX_FORWARD_TOKENS`):
a per-forward bound set by the mapping window, not by `max_length`. Longer
prompts run as chunks of at most this many tokens."""
# Rows per hyper-connection read chunk at prefill (its work buffers are `[rows,
# hc * hidden]` twice, ~380 MB at 8192 rows otherwise).
comptime _INJECT_PAD_ROWS: Int = 64
comptime _AR_DTYPE = DType.float16
comptime _HCB_RESIDENT: Bool = DRAGONFLY_HC_READ_FUSED
"""Site B's `W_down` prefetch in the decode kernel: each core's DMA thread
starts its rows into `HCB_DOWN_SLOT` during the mixer's allreduce. It needs the
fused fp16 read (`DRAGONFLY_HC_READ_FUSED`)."""
comptime PREFILL_HC_PIPE: Int = 1
"""Bit of the `hca_flags` kernel int that the PREFILL kernels read (the decode
kernel's bits are `HCA_RESIDENT_VALID` / `HCA_PREFETCH_NEXT`; prefill ignored
the int)."""
comptime _P_A: Int = 1
comptime _P_MIX: Int = 2
comptime _P_TAIL: Int = 4
comptime _P_ALL: Int = 7
comptime _P_PROJ: Int = 8
comptime _P_T4: Int = 16
comptime _P_OUT: Int = 32
"""Parts of `_gdn_decode_group`: site A's read, the mixer through site A's
write, and site B's read, the MoE and site B's write. A wide launch splits the
mixer into `_P_PROJ`, `_P_T4` (per row group) and `_P_OUT`."""
comptime _NINT_DECODE: Int = _NINT + 4
"""The decode kernel's ints: the prefill kernels' plus the two pool bases and
the two pools' counts in 64-element units (read only with a deferred state)."""
comptime _STATE_MAP_ROWS: Int = 24
"""Rows a decode launch's state maps hold at once: a group's stores, its loads
and the next group's prefetch, at most three row groups (the load releases)."""


@inline(.never)
def _publish_x_slot(dst: F16Ptr, rows: Int, k: Int):
    """Core 0's `X_SLOT[rows, k]` to the DDR rows `dst`, for a stage that
    reads its activation from DDR. Thread 0 of core 0 copies and waits."""
    if Int(npu_core_idx()) != 0 or Int(npu_thread_idx()) != 0:
        return
    _ = DMAOps.wait(
        DMAOps.submit_linear_copy(
            UInt32(0),
            _x_slot().unsafe_bitcast[UInt8](),
            rows * k * 2,
            dst.unsafe_bitcast[UInt8](),
            0,
        )
    )


@always_inline
def _conv_row_bytes(conv_dim: Int) -> Int:
    """Bytes of one conv-pool row `[conv_pool_channels(conv_dim), 3]` fp32."""
    return conv_pool_channels(conv_dim) * (DECODE_CORE_KERNEL_SIZE - 1) * 4


@always_inline
def _rec_row_bytes(nv: Int) -> Int:
    """Bytes of one recurrent-pool row `[nv, 128, 128]` fp32."""
    return nv * _HEAD_DIM * _HEAD_DIM * 4


# ---------------------------------------------------------------------------
# Arena layouts.


struct GdnDecodeScratch:
    """Decode arena, for `rows_cap` (= the MoE row cap) rows: the MoE's
    `MoeLayerScratch` at offset 0 (`moe_half_body` finds it there), site A's
    `HcSiteScratch`, the mixer's regions, site B's `HcSiteScratch`."""

    var total: Int
    var hc_a: Int
    var qkv: Int
    var z: Int
    var a: Int
    var b: Int
    var core: Int
    var attn_out: Int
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
        conv_dim: Int,
        value_dim: Int,
        nv: Int,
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
        var s = Scratch()
        # Wide: the HMX HC read stores 32 padded rows.
        var hrows = max(rows_cap, 32) if wide else rows_cap
        s.bytes = HcSiteScratch(self.hc_a, hrows, hidden, hc, lowrank).total
        # Wide: the mixer's regions hold every row, plus the HMX stores' 32
        # padded rows.
        var mix = max(all_rows, rows_cap) if wide else rows_cap
        var pad = 32 if wide else 0
        self.qkv = s.take((mix + pad) * conv_dim, 2)
        self.z = s.take((mix + pad) * value_dim, 2)
        self.a = s.take(mix * nv, 2)
        self.b = s.take(mix * nv, 2)
        # fp32: the column-split T4 core's recurrence output before the
        # gated norm.
        self.core = s.take(mix * value_dim, 4)
        self.attn_out = s.take((mix + pad) * hidden, 2)
        # With `all_rows`, the regions the HC sites read and write over every
        # row of the launch are sized for all of them.
        var site_rows = max(all_rows, rows_cap)
        self.mid_hs = s.take(site_rows * hc * hidden, 2)
        self.moe_out = s.take(site_rows * hidden, 2)
        self.router_idx = s.take(site_rows * top_k, 4)
        self.hc_b = s.bytes
        s.bytes = HcSiteScratch(self.hc_b, hrows, hidden, hc, lowrank).total
        # A row group past the first reads its sequence rows from here.
        self.row_ids = s.take(rows_cap + 1, 4)
        var extra = site_rows if all_rows > rows_cap else 0
        # Wide: the HMX read's inject store writes whole 8-token blocks.
        var ipad = 8 if wide else 0
        self.xa_all = s.take(extra * hidden, 2)
        self.inject_a_all = s.take((extra + ipad) * hc, 2)
        self.xb_all = s.take(extra * hidden, 2)
        self.inject_b_all = s.take((extra + ipad) * hc, 2)
        self.total = s.bytes


@always_inline
def _hc_read_prefill_chunked[
    num_cores: Int, eps: Float32, mxfp8: Bool = False
](
    x: F16Ptr,
    inject: F16Ptr,
    hs: F16Ptr,
    norm_w: F16Ptr,
    w_down: U8Ptr,
    w_up: U8Ptr,
    w_inject: F16Ptr,
    arena: U8Ptr,
    b_scratch: U8Ptr,
    rows: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    pipe: Bool = False,
):
    """`hc_read_prefill_body` in one pass over all `rows` (the arena reserves
    its work buffers for the row class). The loop shape is kept so a chunk
    size can be reintroduced if memory ever matters more than time."""
    var s = HcSiteScratch(0, rows, hidden, hc, lowrank)
    var r0 = 0
    while r0 < rows:
        var n = rows - r0
        hc_read_prefill_body[num_cores, eps, False, mxfp8](
            x.unsafe_offset(r0 * hidden),
            inject.unsafe_offset(r0 * hc),
            hs.unsafe_offset(r0 * hc * hidden),
            norm_w,
            w_down,
            w_up,
            w_inject,
            arena,
            s,
            b_scratch,
            n,
            hidden,
            hc,
            lowrank,
            pipe,
        )
        r0 += n


struct GdnPrefillScratch:
    """Prefill arena, for `rows_cap` rows."""

    var total: Int
    var x: Int
    var inject: Int
    var qkv: Int
    var z: Int
    var a: Int
    var b: Int
    var conv_out: Int
    var decay: Int
    var beta: Int
    var y: Int
    var gated: Int
    var sh_kn: Int
    var sh_qn: Int
    var sh_dots: Int
    var sh_rows: Int
    var attn_out: Int
    var ar_out: Int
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
        conv_dim: Int,
        value_dim: Int,
        nv: Int,
        b_scratch_bytes: Int,
    ):
        # One union region at offset 0 (HcSiteScratch regions are addressed from
        # the arena base): the hyper-connection read's work buffers, the mixer
        # temporaries and the MoE chunk scratch are never live at the same time...
        var s = Scratch()
        var hc_end = HcSiteScratch(0, rows_cap, hidden, hc, lowrank).total
        self.qkv = s.take(rows_cap * conv_dim, 2)
        self.z = s.take(rows_cap * value_dim, 2)
        self.a = s.take(rows_cap * nv, 2)
        self.b = s.take(rows_cap * nv, 2)
        self.conv_out = s.take(rows_cap * conv_dim, 2)
        self.decay = s.take(rows_cap * nv, 2)
        self.beta = s.take(rows_cap * nv, 2)
        self.y = s.take(rows_cap * value_dim, 2)
        self.gated = s.take(rows_cap * value_dim, 2)
        # The chunk recurrence's per-key-head kn, qn and dot products, every
        # row of the launch (`nk` follows from the two widths).
        var nk = (conv_dim - value_dim) // (2 * _HEAD_DIM)
        self.sh_rows = rows_cap
        var sh = gdn_chunk_shared_layout(rows_cap, nk)
        self.sh_kn = s.take(sh[0], 4)
        self.sh_qn = s.take(sh[1], 4)
        self.sh_dots = s.take(sh[2], 4)
        var mixer_end = s.bytes
        s.bytes = 0
        self.moe_arena = s.take(
            qwen4_exp_moe_prefill_bytes(
                E, top_k, hidden, moe_dim, shared_dim, rows_cap
            ),
            1,
        )
        s.bytes = max(max(hc_end, mixer_end), s.bytes)
        self.x = s.take(rows_cap * hidden, 2)
        # The write reads a block of `_INJECT_PAD_ROWS` tokens' dots at once.
        self.inject = s.take((rows_cap + _INJECT_PAD_ROWS) * hc, 2)
        self.attn_out = s.take(rows_cap * hidden, 2)
        self.moe_ar = self.attn_out
        self.ar_out = s.take(rows_cap * hidden, 2)
        self.moe_out = s.take(rows_cap * hidden, 2)
        self.b_scratch = s.take(b_scratch_bytes, 1)
        self.total = s.bytes


def _prefill_b_scratch_bytes(
    rows_cap: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    conv_dim: Int,
    value_dim: Int,
    nv: Int,
) -> Int:
    """The most any GEMM here croutonizes into (`max_b_scratch_bytes` over the
    five projection shapes and the two hyper-connection shapes)."""
    return max(
        max(
            max(
                max_b_scratch_bytes(rows_cap, hidden, conv_dim),
                max_b_scratch_bytes(rows_cap, hidden, value_dim),
            ),
            max(
                max_b_scratch_bytes(rows_cap, hidden, nv),
                max_b_scratch_bytes(rows_cap, value_dim, hidden),
            ),
        ),
        hc_prefill_b_scratch_bytes(rows_cap, hidden, hc, lowrank),
    )


# ---------------------------------------------------------------------------
# Decode.


@always_inline
def _gdn_decode_group[
    num_cores: Int,
    TOP_K: Int,
    hc_eps: Float32,
    norm_eps: Float32,
    ar_stage: Int,
    moe_impl: Int = 0,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
    hc_once: Bool = False,
    wide: Bool = False,
    deferred: Bool = False,
    MapT: StateMap = NoRegionMap,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hca_norm: F16Ptr,
    hca_down: F16Ptr,
    hca_up: F16Ptr,
    hca_inject: F16Ptr,
    w_qkv: F16Ptr,
    w_z: F16Ptr,
    w_a: F16Ptr,
    w_b: F16Ptr,
    conv_w: F16Ptr,
    dt_bias: F16Ptr,
    a_log: F16Ptr,
    norm_w: F16Ptr,
    conv_pool: F32Ptr,
    conv_rows: U32Ptr,
    rec_pool: F32Ptr,
    rec_rows: U32Ptr,
    row_offsets: U32Ptr,
    w_out: F16Ptr,
    hcb_norm: F16Ptr,
    hcb_down: F16Ptr,
    hcb_up: F16Ptr,
    hcb_inject: F16Ptr,
    gate_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    nv: Int,
    nk: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    hca_flags: Int,
    conv_base: Int,
    rec_base: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
    first: Bool,
    last: Bool,
    part: Int,
    row0: Int,
    next_rows: Int,
    mut conv_map: MapT,
    mut rec_map: MapT,
):
    """One row group of the decode kernel; `part` masks `_P_A`, `_P_MIX` and
    `_P_TAIL`. With `hc_once` they are three calls: the sites over all rows,
    the mixer per group. Every barrier is at this level."""
    comptime MR = qwen4_exp_moe_max_rows[TOP_K]
    comptime dense_mx = (lwf & WF_DENSE_MX8) != 0
    comptime shared_mx8 = (lwf & WF_SHARED_MX8) != 0
    comptime assert (
        not deferred or dense_mx
    ), "a deferred state needs the MXFP8 dense decode core"
    comptime hcb_resident = _HCB_RESIDENT and not dense_mx
    comptime a_resident = HCA_NEXT_RESIDENT and not dense_mx
    var rows = tokens
    var conv_dim = 2 * nk * _HEAD_DIM + nv * _HEAD_DIM
    var value_dim = nv * _HEAD_DIM
    # Row ids stay absolute; a windowed pool's pointer moves back by its first
    # row so `pool + row * row_size` lands in the window.
    var conv_rel = F32Ptr(unsafe_from_address=Int(conv_pool) - conv_base)
    var rec_rel = F32Ptr(unsafe_from_address=Int(rec_pool) - rec_base)
    var sc = GdnDecodeScratch(
        MR,
        TOP_K,
        hidden,
        hc,
        lowrank,
        E,
        moe_dim,
        shared_dim,
        conv_dim,
        value_dim,
        nv,
        moe_impl == 1 or shared_mx8,
        moe_impl == 1,
        QWEN4_EXP_MOE_MAX_ROWS if hc_once else 0,
        wide,
    )
    comptime HR = max(MR, 32) if wide else MR
    var sa = HcSiteScratch(sc.hc_a, HR, hidden, hc, lowrank)
    var sb = HcSiteScratch(sc.hc_b, HR, hidden, hc, lowrank)
    var x_a = region[Float16](
        arena, sc.xa_all if hc_once else sa.x
    ).unsafe_offset(row0 * hidden)
    var inject_a = region[Float16](
        arena, sc.inject_a_all if hc_once else sa.inject
    ).unsafe_offset(row0 * hc)
    var x_b = region[Float16](arena, sc.xb_all if hc_once else sb.x)
    var inject_b = region[Float16](
        arena, sc.inject_b_all if hc_once else sb.inject
    )
    var qkv = region[Float16](arena, sc.qkv)
    var z = region[Float16](arena, sc.z)
    var a = region[Float16](arena, sc.a)
    var b = region[Float16](arena, sc.b)
    var core32 = region[Float32](arena, sc.core)
    var attn_out = region[Float16](arena, sc.attn_out)
    var mid_hs = region[Float16](arena, sc.mid_hs).unsafe_offset(
        row0 * hc * hidden
    )
    var moe_out = region[Float16](arena, sc.moe_out)
    var router_idx = region[Int32](arena, sc.router_idx)
    var do_a = (part & _P_A) != 0
    var do_mix = (part & _P_MIX) != 0
    var do_proj = do_mix
    var do_t4 = do_mix
    var do_out = do_mix
    comptime if wide:
        do_proj = (part & (_P_MIX | _P_PROJ)) != 0
        do_t4 = (part & (_P_MIX | _P_T4)) != 0
        do_out = (part & (_P_MIX | _P_OUT)) != 0
    comptime hoist_ok = wide and hc_once and dense_mx
    if first and do_a:
        glm53_stamp_open(arena.unsafe_offset(sc.total))
    if do_a:
        prefetch_code_first()
    # G2: the T4 core's state, conv taps and windows, `dt_bias` and `A_log` do
    # not depend on the projections: the DMA thread starts them now into
    # `HCB_DOWN_SLOT` (unused by the MXFP8 kernel) and `_stage_load_cols2`...
    var t4_base = resident_slot[UInt8, HCB_DOWN_SLOT]()
    var t4_half = 0
    var t4_pp = False
    comptime if dense_mx:
        comptime assert (
            decode_core2_resident_bytes[_HEAD_DIM, _HEAD_DIM](8, 5, 6)
            <= HCB_DOWN_SLOT_BYTES
        ), "the T4 core's prefetch region does not fit HCB_DOWN_SLOT"
        # The first group's state starts under site A's read; a hoisted flow
        # starts each group's at its T4 part (the HMX stages own VTCM before).
        var hoisted_a = False
        var t4_pre = False
        comptime if hoist_ok:
            hoisted_a = rows > MR and any_hmx_arm(rows)
            t4_pre = (part & _P_T4) != 0
            # Two state buffers (HCB_DOWN_SLOT, then ROUTER_SLOT, free since
            # wide skips the router prefetch) let a hoisted T4 step prefetch
            # the next group under its compute.
            if t4_pre:
                var bnd = decode_core_cols_bounds[_HEAD_DIM, num_cores](MR, nv)
                t4_half = align_up(
                    decode_core2_resident_bytes[_HEAD_DIM, _HEAD_DIM](
                        bnd[0], bnd[1], bnd[2]
                    ),
                    128,
                )
                t4_pp = 2 * t4_half <= HCB_DOWN_SLOT_BYTES + ROUTER_SLOT_BYTES
                if t4_pp and ((row0 // MR) & 1) == 1:
                    t4_base = t4_base.unsafe_offset(t4_half)
                if t4_pp and row0 > 0:
                    t4_pre = False
        if (do_a and not hoisted_a) or (do_mix and not first) or t4_pre:
            _prefetch_cols2[_HEAD_DIM, _HEAD_DIM, deferred](
                _col_plan2[_HEAD_DIM, _HEAD_DIM, num_cores](
                    batch,
                    nv,
                    nk,
                    t4_base,
                    conv_pool_channels(conv_dim),
                ),
                t4_base,
                conv_w,
                conv_rel,
                conv_rows,
                rec_rel,
                rec_rows,
                row_offsets,
                dt_bias,
                a_log,
                conv_map,
                rec_map,
            )

    # Both HC reads take the HMX arm past its crossover (all rows at once); the
    # wide flavor has no HC prefetch or resident `W_down` to wait on.
    var hc_hmx = False
    comptime if wide and hc_once and dense_mx:
        comptime assert not (
            hcb_resident or a_resident
        ), "the HMX HC read leaves a resident W_down unwaited"
        hc_hmx = dense_arm(STAGE_HC, rows) == ARM_HMX
    if do_a:
        # 1. Site A read; ends with a global barrier. With `HCA_RESIDENT_VALID`
        # the previous launch left this layer's `W_down` rows in
        # `NEXT_HCA_DOWN_SLOT` (next-layer prefetch); nothing is pending here.
        if hc_hmx:
            hc_read_decode_hmx[num_cores, hc_eps, ST_GL_HC_A_NORM](
                x_a,
                inject_a,
                hs,
                hca_norm,
                hca_down.unsafe_bitcast[UInt8](),
                hca_up.unsafe_bitcast[UInt8](),
                hca_inject,
                arena,
                sa,
                rows,
                hidden,
                hc,
                lowrank,
            )
        else:
            hc_read_decode_body[
                num_cores,
                HC_DECODE_MAX_ROWS,
                hc_eps,
                stamp_base=ST_GL_HC_A_NORM,
                down_resident=a_resident,
                down_slot=NEXT_HCA_DOWN_SLOT,
                mxfp8=dense_mx,
            ](
                x_a,
                inject_a,
                hs,
                hca_norm,
                hca_down.unsafe_bitcast[UInt8](),
                hca_up.unsafe_bitcast[UInt8](),
                hca_inject,
                arena,
                sa,
                rows,
                hidden,
                hc,
                lowrank,
                0,
                False,
                (hca_flags & HCA_RESIDENT_VALID) != 0,
            )
        glm53_stamp(ST_GL_HC_A_READ)
        prefetch_code_rest()
    var hcb_handle: UInt32 = 0
    var hcb_pending = False
    # The wide flavor prefetches only the MoE's shared expert (above
    # `RESIDENT_TOP`, outside every slot its stages use).
    comptime hcs_pf_on = dense_mx and ar_stage != 0 and not wide
    var pf = last or not hc_once
    if do_proj or do_t4 or do_out:
        # 2. The four projections, one region each, all reading `x` from this
        # core's `X_SLOT`, staged once: no barrier between them. `a` and `b`
        # (nv rows each) run side by side on the two halves of the cores.
        var xs = _x_slot()
        if do_proj:
            if wide and rows > MR:
                # Past `MR` rows the projections run once over all rows: HMX
                # above the crossover (`x` from DDR), else GEMV groups of
                # `MR`; `a` and `b` always run in groups on the staged slot.
                comptime if hoist_ok:
                    var qkvz_hmx = dense_arm(STAGE_QKVZ, rows) == ARM_HMX
                    if qkvz_hmx:
                        decode_hmx_qkvz[num_cores](
                            qkv,
                            z,
                            x_a,
                            w_qkv.unsafe_bitcast[UInt8](),
                            w_z.unsafe_bitcast[UInt8](),
                            rows,
                            hidden,
                            conv_dim,
                            value_dim,
                        )
                        glm53_stamp(ST_GL_GEMV_QKV)
                        glm53_stamp(ST_GL_GEMV_Z)
                    var r0p = 0
                    while r0p < rows:
                        var np = min(MR, rows - r0p)
                        _stage_x[MR](
                            x_a.unsafe_offset(r0p * hidden), np, hidden
                        )
                        var xg = _x_slot()
                        if not qkvz_hmx:
                            gdn_gemv_mxfp8_prestaged[num_cores, MR](
                                qkv.unsafe_offset(r0p * conv_dim),
                                w_qkv.unsafe_bitcast[UInt8](),
                                conv_dim,
                                z.unsafe_offset(r0p * value_dim),
                                w_z.unsafe_bitcast[UInt8](),
                                value_dim,
                                xg,
                                np,
                                hidden,
                            )
                        _gemv_pair_prestaged[num_cores, MR](
                            a.unsafe_offset(r0p * nv),
                            w_a,
                            b.unsafe_offset(r0p * nv),
                            w_b,
                            xg,
                            np,
                            hidden,
                            nv,
                        )
                        core_barrier()
                        r0p += np
                    glm53_stamp(ST_GL_GEMV_AB)
            else:
                _stage_x[MR](x_a, rows, hidden)
                glm53_stamp(ST_GL_STAGE_X)
                comptime if dense_mx:
                    # One prestaged-A call for qkv and z, their row-tiles dealt
                    # over every core and thread.
                    gdn_gemv_mxfp8_prestaged[num_cores, MR](
                        qkv,
                        w_qkv.unsafe_bitcast[UInt8](),
                        conv_dim,
                        z,
                        w_z.unsafe_bitcast[UInt8](),
                        value_dim,
                        xs,
                        rows,
                        hidden,
                    )
                    glm53_stamp(ST_GL_GEMV_QKV)
                    glm53_stamp(ST_GL_GEMV_Z)
                else:
                    _gemv_rows_prestaged[num_cores, MR](
                        qkv, xs, w_qkv, rows, hidden, conv_dim
                    )
                    glm53_stamp(ST_GL_GEMV_QKV)
                    _gemv_rows_prestaged[num_cores, MR](
                        z, xs, w_z, rows, hidden, value_dim
                    )
                    glm53_stamp(ST_GL_GEMV_Z)
                _gemv_pair_prestaged[num_cores, MR](
                    a, w_a, b, w_b, xs, rows, hidden, nv
                )
                glm53_stamp(ST_GL_GEMV_AB)
            global_barrier[num_cores]()
            glm53_stamp(ST_GL_BAR_PROJ)
            prefetch_code_more(0)
        if not (do_t4 or do_out):
            return
        # 3. The T4 core, then `out_proj`. Every core runs every stage, with or
        # without work.
        if do_t4:
            comptime if dense_mx:
                # A hoisted group's T4 core reads its rows of the all-row
                # regions.
                var arow = 0
                comptime if hoist_ok:
                    arow = row0 if (part & _P_T4) != 0 else 0
                var qkv_t4 = qkv.unsafe_offset(arow * conv_dim)
                var a_t4 = a.unsafe_offset(arow * nv)
                var b_t4 = b.unsafe_offset(arow * nv)
                var core32_t4 = core32.unsafe_offset(arow * value_dim)
                var res_base = t4_base
                var cplan2 = _col_plan2[_HEAD_DIM, _HEAD_DIM, num_cores](
                    batch,
                    nv,
                    nk,
                    res_base,
                    conv_pool_channels(conv_dim),
                )
                _stage_load_cols2[_HEAD_DIM, _HEAD_DIM, deferred](
                    cplan2,
                    res_base,
                    qkv_t4,
                    a_t4,
                    b_t4,
                    row_offsets,
                    conv_map,
                    rec_map,
                )
                glm53_stamp(ST_GL_LOAD)
                # The next group's state, windows and taps start into the
                # other buffer under this group's compute; its waits, and
                # those of this group's stores, are the next load stage's.
                var defer = t4_pp and next_rows > 0
                if defer:
                    var nbase = t4_base.unsafe_offset(t4_half) if (
                        (row0 // MR) & 1
                    ) == 0 else t4_base.unsafe_offset(-t4_half)
                    _prefetch_cols2[_HEAD_DIM, _HEAD_DIM, deferred](
                        _col_plan2[_HEAD_DIM, _HEAD_DIM, num_cores](
                            next_rows,
                            nv,
                            nk,
                            nbase,
                            conv_pool_channels(conv_dim),
                        ),
                        nbase,
                        conv_w,
                        conv_rel,
                        conv_rows.unsafe_offset(MR),
                        rec_rel,
                        rec_rows.unsafe_offset(MR),
                        row_offsets,
                        dt_bias,
                        a_log,
                        conv_map,
                        rec_map,
                    )
                # No barrier: the stamp stays, an empty stage, so trace tables
                # keep their ids.
                glm53_stamp(ST_GL_BAR_LOAD)
                _stage_conv_cols2[_HEAD_DIM, _HEAD_DIM](cplan2, res_base)
                glm53_stamp(ST_GL_CONV)
                _stage_prep_cols2[_HEAD_DIM, _HEAD_DIM](cplan2)
                glm53_stamp(ST_GL_PREP)
                _stage_recurrence_cols2[_HEAD_DIM, _HEAD_DIM](cplan2, res_base)
                glm53_stamp(ST_GL_RECUR)
                _stage_store_cols2[_HEAD_DIM, _HEAD_DIM](
                    cplan2, core32_t4, row_offsets, not defer
                )
                glm53_stamp(ST_GL_STORE)
                global_barrier[num_cores]()
                glm53_stamp(ST_GL_BAR_T4)
                _stage_store_state_cols2[_HEAD_DIM, _HEAD_DIM, deferred](
                    cplan2,
                    conv_rel,
                    conv_rows,
                    rec_rel,
                    rec_rows,
                    conv_map,
                    rec_map,
                    not defer,
                )
            else:
                var cplan = _col_plan[_HEAD_DIM, _HEAD_DIM, num_cores](
                    batch,
                    nv,
                    nk,
                    resident_slot[Float32, WIN_SLOT](),
                    conv_pool_channels(conv_dim),
                )
                debug_assert(
                    cplan.pairs() * _window_floats(2 * _HEAD_DIM) * 4
                    <= WIN_SLOT_BYTES,
                    "the key heads' windows do not fit WIN_SLOT",
                )
                _stage_load_cols[_HEAD_DIM, _HEAD_DIM](
                    cplan,
                    qkv,
                    conv_w,
                    conv_rel,
                    conv_rows,
                    rec_rel,
                    rec_rows,
                    row_offsets,
                )
                glm53_stamp(ST_GL_LOAD)
                # No barrier: the stamp stays, an empty stage, so trace tables
                # keep their ids.
                glm53_stamp(ST_GL_BAR_LOAD)
                _stage_conv_cols[_HEAD_DIM, _HEAD_DIM](
                    cplan, a, b, dt_bias, a_log, row_offsets
                )
                glm53_stamp(ST_GL_CONV)
                _stage_prep_cols[_HEAD_DIM, _HEAD_DIM](
                    cplan, conv_rel, conv_rows
                )
                glm53_stamp(ST_GL_PREP)
                _stage_recurrence_cols[_HEAD_DIM, _HEAD_DIM](cplan)
                glm53_stamp(ST_GL_RECUR)
                _stage_store_cols[_HEAD_DIM, _HEAD_DIM](
                    cplan, core32, rec_rel, rec_rows, row_offsets
                )
                glm53_stamp(ST_GL_STORE)
                global_barrier[num_cores]()
                glm53_stamp(ST_GL_BAR_T4)
                _stage_store_windows_cols[_HEAD_DIM, _HEAD_DIM](
                    cplan, conv_rel, conv_rows
                )
        if not do_out:
            return
        # 4. The gated norm of every row on every core into `X_SLOT` (free
        # since `BAR_PROJ`), the `out_proj` GEMV on it, then the mixer's
        # allreduce, in place. The GEMV's stamp covers the norm.
        _stage_gated_norm_rows[_HEAD_DIM](
            xs, core32, z, norm_w, rows * nv, norm_eps
        )
        comptime if dense_mx:
            comptime if wide:
                # The prestaged-A MXFP8 GEMV reads the gated rows in place.
                # Above its crossover the HMX arm reads them from DDR: core 0
                # publishes `X_SLOT` into `x_a` and one barrier orders it.
                if dense_arm(STAGE_OUT_PROJ, rows) == ARM_HMX:
                    _publish_x_slot(x_a, rows, value_dim)
                    global_barrier[num_cores]()
                    decode_hmx_mx8[num_cores](
                        attn_out,
                        x_a,
                        w_out.unsafe_bitcast[UInt8](),
                        rows,
                        value_dim,
                        hidden,
                    )
                else:
                    var o0 = 0
                    while o0 < rows:
                        var on = min(HVX_GROUP_ROWS, rows - o0)
                        gdn_gemv_mxfp8_prestaged[num_cores, HVX_GROUP_ROWS](
                            attn_out.unsafe_offset(o0 * hidden),
                            w_out.unsafe_bitcast[UInt8](),
                            hidden,
                            attn_out.unsafe_offset(o0 * hidden),
                            w_out.unsafe_bitcast[UInt8](),
                            0,
                            xs.unsafe_offset(o0 * value_dim),
                            on,
                            value_dim,
                        )
                        o0 += on
            else:
                # The prestaged-A MXFP8 GEMV reads the gated rows in place, so
                # there is no publish and no barrier before it.
                gdn_gemv_mxfp8_prestaged[num_cores, MR](
                    attn_out,
                    w_out.unsafe_bitcast[UInt8](),
                    hidden,
                    attn_out,
                    w_out.unsafe_bitcast[UInt8](),
                    0,
                    xs,
                    rows,
                    value_dim,
                )
        else:
            _gemv_rows_prestaged[num_cores, MR](
                attn_out, xs, w_out, rows, value_dim, hidden
            )
        glm53_stamp(ST_GL_GEMV_OUT)
        # Under the allreduce's exchange and sum, the DMA thread of every core
        # starts its rows of site B's `W_down` (409,600 B at 16 cores) into its
        # own `HCB_DOWN_SLOT`; the slice sum's scratch stays below it.
        var router_handle: UInt32 = 0
        var shared_handles = SharedHandles(fill=0)
        var hcs_pf = HcsPrefetch.none()
        comptime if ar_stage != 0:
            qwen4_exp_allreduce_begin[num_cores, ST_GL_AR](
                attn_out, rows * hidden * 2, n_ranks, data, tcm, signals
            )
            # moe_impl=1 streams the packed shared grids itself in phase 1; the
            # prefetch sizes its DMA by the fp16 footprint (2x the packed grid), so
            # running it there would read past the grids.
            comptime if moe_impl == 0 and not shared_mx8 and not wide:
                if pf:
                    var prefetch_handles = prefetch_shared_gate_up_begin[
                        num_cores
                    ](
                        sh_gate.unsafe_bitcast[UInt8](),
                        sh_up.unsafe_bitcast[UInt8](),
                        shared_dim,
                        hidden,
                    )
                    prefetch_shared_gate_up_wait[num_cores](
                        prefetch_handles, shared_dim
                    )
            comptime if hcb_resident:
                hcb_handle = hc_down_prefetch_begin[num_cores](
                    hcb_down, lowrank, hc * hidden
                )
                hcb_pending = True
            # The MoE's router slice (164 KB at 16 cores) streams into
            # `ROUTER_SLOT` on the DMA thread under the collective;
            # the (deferred) wait follows the allreduce's closing barrier.
            comptime if moe_impl == 1 and not wide:
                if pf:
                    router_handle = moe_router_prefetch_begin[num_cores](
                        gate_w, E, hidden
                    )
            comptime if moe_impl == 1 and shared_mx8:
                # The shared expert's tiles (0.85 MB a SoC at MXFP8) the same way.
                if pf:
                    shared_handles = moe_shared_prefetch_begin[
                        FFN_W_MXFP8, num_cores
                    ](
                        sh_gate.unsafe_bitcast[UInt8](),
                        sh_down.unsafe_bitcast[UInt8](),
                        hidden,
                        shared_dim,
                    )
            # Site B's streamed HC weights (464 KB a core) land in `HCS_SLOT`
            # under the allreduce; the read then only publishes their flags.
            comptime if hcs_pf_on:
                if pf:
                    hcs_pf = hcs_prefetch_begin(
                        hcb_down.unsafe_bitcast[UInt8](),
                        hcb_up.unsafe_bitcast[UInt8](),
                        rows,
                        hidden,
                    )
            qwen4_exp_allreduce_end[num_cores, ST_GL_AR](
                attn_out, rows * hidden * 2, n_ranks, data
            )
            comptime if hcs_pf_on:
                hcs_prefetch_wait(hcs_pf)
            comptime if moe_impl == 1 and not wide:
                if pf:
                    moe_router_prefetch_wait[num_cores](router_handle, E)
            comptime if moe_impl == 1 and shared_mx8:
                if pf:
                    moe_shared_prefetch_wait[FFN_W_MXFP8, num_cores](
                        shared_handles, hidden, shared_dim
                    )
        else:
            global_barrier[num_cores]()
            glm53_stamp(ST_GL_AR)
            glm53_stamp(ST_GL_AR + 1)
            comptime if hcb_resident:
                hcb_handle = hc_down_prefetch_begin[num_cores](
                    hcb_down, lowrank, hc * hidden
                )
                hcb_pending = True
            glm53_stamp(ST_GL_AR + 2)
        # 5. Site A write, site B read, the MoE (its own allreduce), site B write.
        prefetch_code_more(1)
        hc_write_body[num_cores](
            mid_hs, hs, attn_out, inject_a, rows, hidden, hc
        )
        glm53_stamp(ST_GL_HC_A_WRITE)
        global_barrier[num_cores]()
        glm53_stamp(ST_GL_BAR_HC_A_WRITE)
    if (part & _P_TAIL) == 0:
        return
    if hc_hmx:
        hc_read_decode_hmx[num_cores, hc_eps, ST_GL_HC_B_NORM](
            x_b,
            inject_b,
            mid_hs,
            hcb_norm,
            hcb_down.unsafe_bitcast[UInt8](),
            hcb_up.unsafe_bitcast[UInt8](),
            hcb_inject,
            arena,
            sb,
            rows,
            hidden,
            hc,
            lowrank,
        )
    else:
        hc_read_decode_body[
            num_cores,
            HC_DECODE_MAX_ROWS,
            hc_eps,
            stamp_base=ST_GL_HC_B_NORM,
            down_resident=hcb_resident,
            wait_stamp=ST_GL_PREFETCH_WAIT,
            mxfp8=dense_mx,
            stream_prefetched=hcs_pf_on,
        ](
            x_b,
            inject_b,
            mid_hs,
            hcb_norm,
            hcb_down.unsafe_bitcast[UInt8](),
            hcb_up.unsafe_bitcast[UInt8](),
            hcb_inject,
            arena,
            sb,
            rows,
            hidden,
            hc,
            lowrank,
            hcb_handle,
            hcb_pending,
        )
    glm53_stamp(ST_GL_HC_B_READ)
    var moe_ranks = n_ranks if ar_stage != 0 else 1
    var next_handle: UInt32 = 0
    # No next-layer `W_down` prefetch for an MXFP8 `dense_*` copy (its rows
    # are not core-sliceable; the host passes `hca_flags == 0` there too).
    var prefetch_next = (hca_flags & HCA_PREFETCH_NEXT) != 0 and not dense_mx
    moe_half_body[
        num_cores,
        TOP_K,
        shared_mxfp6=moe_impl == 1 or shared_mx8,
        own_trace=False,
        shared_prefetched=ar_stage != 0
        and moe_impl == 0
        and not shared_mx8
        and not wide,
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
        gate_w,
        sh_gate.unsafe_bitcast[UInt8](),
        sh_up.unsafe_bitcast[UInt8](),
        sh_down.unsafe_bitcast[UInt8](),
        sh_scale,
        w_gate_up,
        w_down,
        w_sh_gate_up,
        rows,
        hidden,
        E,
        moe_dim,
        shared_dim,
        moe_ranks,
        data,
        tcm,
        signals,
    )
    # Next-layer prefetch: under the MoE allreduce's exchange and sum, every
    # core's DMA thread starts its rows of the next layer's site-A `W_down`
    # into `NEXT_HCA_DOWN_SLOT`.
    comptime if HCA_NEXT_RESIDENT:
        if prefetch_next:
            next_handle = hc_down_prefetch_begin[num_cores, NEXT_HCA_DOWN_SLOT](
                next_hca_down, lowrank, hc * hidden
            )
        qwen4_exp_allreduce_end[num_cores, ST_QE_AR](
            moe_out, rows * hidden * 2, moe_ranks, data
        )
    # The MoE's allreduce ends with a global barrier, which orders every core's
    # `moe_out` before site B's write reads it. With `ar_stage == 0` the MoE
    # runs on one rank and has no allreduce, so the layer keeps its own.
    comptime if ar_stage == 0:
        global_barrier[num_cores]()
    glm53_stamp(ST_GL_BAR_MOE)
    hc_write_body[num_cores](
        out_hs, mid_hs, moe_out, inject_b, rows, hidden, hc
    )
    glm53_stamp(ST_GL_HC_B_WRITE)
    # The slot must be whole before the launch ends: the next layer's kernel
    # reads it without a wait. Only the DMA thread waits; the HVX threads'
    # stage is empty.
    comptime if HCA_NEXT_RESIDENT:
        if prefetch_next:
            hc_down_prefetch_wait[num_cores, NEXT_HCA_DOWN_SLOT](
                next_handle, lowrank, hc * hidden
            )
            glm53_stamp(ST_GL_NEXT_HCA_WAIT)
    if last:
        glm53_stamp_close()


@inline(.never)
def qwen4_exp_gdn_layer_kernel[
    num_cores: Int,
    TOP_K: Int,
    hc_eps: Float32,
    norm_eps: Float32,
    ar_stage: Int,
    moe_impl: Int = 0,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
    wide: Bool = False,
    state_deferred: Bool = False,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hca_norm: F16Ptr,
    hca_down: F16Ptr,
    hca_up: F16Ptr,
    hca_inject: F16Ptr,
    w_qkv: F16Ptr,
    w_z: F16Ptr,
    w_a: F16Ptr,
    w_b: F16Ptr,
    conv_w: F16Ptr,
    dt_bias: F16Ptr,
    a_log: F16Ptr,
    norm_w: F16Ptr,
    conv_pool: F32Ptr,
    conv_rows: U32Ptr,
    rec_pool: F32Ptr,
    rec_rows: U32Ptr,
    row_offsets: U32Ptr,
    w_out: F16Ptr,
    hcb_norm: F16Ptr,
    hcb_down: F16Ptr,
    hcb_up: F16Ptr,
    hcb_inject: F16Ptr,
    gate_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    nv: Int,
    nk: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    hca_flags: Int,
    conv_base: Int,
    rec_base: Int,
    conv_elems: Int,
    rec_elems: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Decode entry point (`tokens == batch`): the layer body per group of at
    most `qwen4_exp_moe_max_rows` rows, barriers between groups. With
    `hc_once_for[lwf]` the HC sites and the MoE run once over all rows."""
    comptime assert not wide or (
        (lwf & WF_DENSE_MX8) != 0
    ), "wide needs WF_DENSE_MX8 in lwf and the decode phase"
    comptime MR = qwen4_exp_moe_max_rows[TOP_K]
    comptime hc_once = hc_once_for[lwf]
    comptime dense_mx = (lwf & WF_DENSE_MX8) != 0
    comptime assert (
        3 * MR <= _STATE_MAP_ROWS
    ), "GDN: three row groups outgrow the state maps' slots"
    var groups = ceildiv(tokens, MR)
    # The conv and recurrent maps are this launch's mappers; a state region
    # pins at most two granules.
    comptime assert (
        not state_deferred or 2 * 2 * _STATE_MAP_ROWS <= KV_MAP_GRANULE_BUDGET
    ), "GDN: the state maps exceed the core's granule budget"
    comptime MapT = (
        RegionMap[
            DType.float32, _STATE_MAP_ROWS
        ] if state_deferred else NoRegionMap
    )
    var conv_map: MapT
    var rec_map: MapT
    comptime if state_deferred:
        conv_map = RegionMap[DType.float32, _STATE_MAP_ROWS](
            deferred_pool[DType.float32](conv_pool, conv_elems)
        )
        rec_map = RegionMap[DType.float32, _STATE_MAP_ROWS](
            deferred_pool[DType.float32](rec_pool, rec_elems)
        )
    else:
        conv_map = NoRegionMap()
        rec_map = NoRegionMap()
    comptime hoist_ok = wide and hc_once and dense_mx
    # Hoisted: site A, the projections over all rows, one T4 step per row
    # group, `out_proj` + allreduce + site A's write over all rows, the tail.
    var hoist = False
    comptime if hoist_ok:
        hoist = tokens > MR and any_hmx_arm(tokens)
    var steps = groups + 2 if hc_once else groups
    if hoist:
        steps = groups + 4
    var row_ids = region[UInt32](
        arena,
        GdnDecodeScratch(
            MR,
            TOP_K,
            hidden,
            hc,
            lowrank,
            E,
            moe_dim,
            shared_dim,
            2 * nk * _HEAD_DIM + nv * _HEAD_DIM,
            nv * _HEAD_DIM,
            nv,
            moe_impl == 1 or (lwf & WF_SHARED_MX8) != 0,
            moe_impl == 1,
            QWEN4_EXP_MOE_MAX_ROWS if hc_once else 0,
            wide,
        ).row_ids,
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
            if hoist:
                g = 0
                if step == 0:
                    part = _P_A
                elif step == 1:
                    part = _P_PROJ
                elif step == groups + 2:
                    part = _P_OUT
                elif step == groups + 3:
                    part = _P_TAIL
                else:
                    part = _P_T4
                    g = step - 2
        var r0 = g * MR
        var n = min(MR, tokens - r0)
        var rows_arg = n
        var batch_arg = n
        var first = g == 0
        var last = g + 1 == groups
        comptime if hc_once:
            if part == _P_A:
                rows_arg = tokens
                last = False
            elif part == _P_TAIL:
                rows_arg = tokens
                batch_arg = tokens
                first = False
                last = True
            if hoist:
                if part == _P_PROJ or part == _P_OUT:
                    rows_arg = tokens
                    batch_arg = tokens
                    first = False
                    last = part == _P_OUT
                elif part == _P_T4:
                    first = False
                    last = False
        var flags = hca_flags
        var rows_at = row_offsets
        if g > 0:
            flags &= ~HCA_RESIDENT_VALID
            comptime if hc_once:
                if g == 1 and not hoist:
                    qwen4_exp_write_row_ids(row_ids, MR)
                    global_barrier[num_cores]()
            else:
                # The arena is group-local: the group's rows are 0..n-1.
                global_barrier[num_cores]()
                if g == 1:
                    qwen4_exp_write_row_ids(row_ids, MR)
                    global_barrier[num_cores]()
            rows_at = row_ids
        if hoist:
            flags &= ~HCA_RESIDENT_VALID
            if step == 1:
                qwen4_exp_write_row_ids(row_ids, MR)
                global_barrier[num_cores]()
            if part == _P_T4:
                rows_at = row_ids
        if g + 1 < groups:
            flags &= ~HCA_PREFETCH_NEXT
        var next_rows = 0
        comptime if hoist_ok:
            if hoist and part == _P_T4 and g + 1 < groups:
                next_rows = min(MR, tokens - (g + 1) * MR)
        _gdn_decode_group[
            num_cores,
            TOP_K,
            hc_eps,
            norm_eps,
            ar_stage,
            moe_impl,
            w_e,
            lwf,
            hc_once,
            wide,
            state_deferred,
            MapT,
        ](
            out_hs.unsafe_offset(r0 * hc * hidden),
            hs.unsafe_offset(r0 * hc * hidden),
            arena,
            hca_norm,
            hca_down,
            hca_up,
            hca_inject,
            w_qkv,
            w_z,
            w_a,
            w_b,
            conv_w,
            dt_bias,
            a_log,
            norm_w,
            conv_pool,
            conv_rows.unsafe_offset(r0),
            rec_pool,
            rec_rows.unsafe_offset(r0),
            rows_at,
            w_out,
            hcb_norm,
            hcb_down,
            hcb_up,
            hcb_inject,
            gate_w,
            sh_gate,
            sh_up,
            sh_down,
            sh_scale,
            w_gate_up,
            w_down,
            w_sh_gate_up,
            next_hca_down,
            hidden,
            hc,
            lowrank,
            nv,
            nk,
            E,
            moe_dim,
            shared_dim,
            n_ranks,
            rows_arg,
            batch_arg,
            rows_cap,
            flags,
            conv_base,
            rec_base,
            data,
            tcm,
            signals,
            first,
            last,
            part,
            r0 if (part == _P_MIX or (hoist_ok and part == _P_T4)) else 0,
            next_rows,
            conv_map,
            rec_map,
        )
    comptime if state_deferred:
        conv_map.release()
        rec_map.release()


@inline(.never)
def qwen4_exp_gdn_layer_kernel_packed[
    num_cores: Int,
    TOP_K: Int,
    hc_eps: Float32,
    norm_eps: Float32,
    ar_stage: Int,
    moe_impl: Int = 0,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
    wide: Bool = False,
    state_deferred: Bool = False,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hca_norm: F16Ptr,
    hca_down: F16Ptr,
    hca_up: F16Ptr,
    hca_inject: F16Ptr,
    w_qkv: F16Ptr,
    w_z: F16Ptr,
    w_a: F16Ptr,
    w_b: F16Ptr,
    conv_w: F16Ptr,
    dt_bias: F16Ptr,
    a_log: F16Ptr,
    norm_w: F16Ptr,
    conv_pool: F32Ptr,
    conv_rows: U32Ptr,
    rec_pool: F32Ptr,
    rec_rows: U32Ptr,
    row_offsets: U32Ptr,
    w_out: F16Ptr,
    hcb_norm: F16Ptr,
    hcb_down: F16Ptr,
    hcb_up: F16Ptr,
    hcb_inject: F16Ptr,
    gate_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    nv: Int,
    nk: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    hca_flags: Int,
    conv_base: Int,
    rec_base: Int,
    conv_elems: Int,
    rec_elems: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Packed-launch entry: `fix` rebases the pointer arguments."""
    comptime assert not wide or (
        (lwf & WF_DENSE_MX8) != 0
    ), "wide needs WF_DENSE_MX8 in lwf and the decode phase"
    var raw = StaticTuple[Int, 34](
        Int(out_hs),
        Int(hs),
        Int(arena),
        Int(hca_norm),
        Int(hca_down),
        Int(hca_up),
        Int(hca_inject),
        Int(w_qkv),
        Int(w_z),
        Int(w_a),
        Int(w_b),
        Int(conv_w),
        Int(dt_bias),
        Int(a_log),
        Int(norm_w),
        Int(conv_pool),
        Int(conv_rows),
        Int(rec_pool),
        Int(rec_rows),
        Int(row_offsets),
        Int(w_out),
        Int(hcb_norm),
        Int(hcb_down),
        Int(hcb_up),
        Int(hcb_inject),
        Int(gate_w),
        Int(sh_gate),
        Int(sh_up),
        Int(sh_down),
        Int(sh_scale),
        Int(w_gate_up),
        Int(w_down),
        Int(w_sh_gate_up),
        Int(next_hca_down),
    )
    qwen4_exp_gdn_layer_kernel[
        num_cores,
        TOP_K,
        hc_eps,
        norm_eps,
        ar_stage,
        moe_impl,
        w_e,
        lwf,
        wide,
        state_deferred,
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
        layer_ptr[Float32](raw, fix, 15),
        layer_ptr[UInt32](raw, fix, 16),
        layer_ptr[Float32](raw, fix, 17),
        layer_ptr[UInt32](raw, fix, 18),
        layer_ptr[UInt32](raw, fix, 19),
        layer_ptr[Float16](raw, fix, 20),
        layer_ptr[Float16](raw, fix, 21),
        layer_ptr[Float16](raw, fix, 22),
        layer_ptr[Float16](raw, fix, 23),
        layer_ptr[Float16](raw, fix, 24),
        layer_ptr[Float16](raw, fix, 25),
        layer_ptr[Float16](raw, fix, 26),
        layer_ptr[Float16](raw, fix, 27),
        layer_ptr[Float16](raw, fix, 28),
        layer_ptr[Float16](raw, fix, 29),
        layer_ptr[UInt8](raw, fix, 30),
        layer_ptr[UInt8](raw, fix, 31),
        layer_ptr[UInt8](raw, fix, 32),
        layer_ptr[Float16](raw, fix, 33),
        hidden,
        hc,
        lowrank,
        nv,
        nk,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        rows_cap,
        hca_flags,
        conv_base,
        rec_base,
        conv_elems,
        rec_elems,
        data,
        tcm,
        signals,
    )


# ---------------------------------------------------------------------------
# Prefill: three kernels.


@inline(.never)
def qwen4_exp_gdn_layer_prefill_a_kernel[
    num_cores: Int,
    TOP_K: Int,
    hc_eps: Float32,
    norm_eps: Float32,
    lwf: Int = 0,
    state_deferred: Bool = False,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hca_norm: F16Ptr,
    hca_down: F16Ptr,
    hca_up: F16Ptr,
    hca_inject: F16Ptr,
    w_qkv: F16Ptr,
    w_z: F16Ptr,
    w_a: F16Ptr,
    w_b: F16Ptr,
    conv_w: F16Ptr,
    dt_bias: F16Ptr,
    a_log: F16Ptr,
    norm_w: F16Ptr,
    conv_pool: F32Ptr,
    conv_rows: U32Ptr,
    rec_pool: F32Ptr,
    rec_rows: U32Ptr,
    row_offsets: U32Ptr,
    w_out: F16Ptr,
    hcb_norm: F16Ptr,
    hcb_down: F16Ptr,
    hcb_up: F16Ptr,
    hcb_inject: F16Ptr,
    gate_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    nv: Int,
    nk: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    hca_flags: Int,
    conv_base: Int,
    rec_base: Int,
    conv_elems: Int,
    rec_elems: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The prefill read half: site A read through the `out_proj` GEMM;
    `attn_out` is this rank's partial. Every barrier is at this level."""
    comptime dense_mx = (lwf & WF_DENSE_MX8) != 0
    var rows = tokens
    var conv_dim = 2 * nk * _HEAD_DIM + nv * _HEAD_DIM
    var value_dim = nv * _HEAD_DIM
    var b_bytes = _prefill_b_scratch_bytes(
        rows_cap, hidden, hc, lowrank, conv_dim, value_dim, nv
    )
    var sc = GdnPrefillScratch(
        rows_cap,
        TOP_K,
        hidden,
        hc,
        lowrank,
        E,
        moe_dim,
        shared_dim,
        conv_dim,
        value_dim,
        nv,
        b_bytes,
    )
    var x_a = region[Float16](arena, sc.x)
    var inject_a = region[Float16](arena, sc.inject)
    var qkv = region[Float16](arena, sc.qkv)
    var z = region[Float16](arena, sc.z)
    var a = region[Float16](arena, sc.a)
    var b = region[Float16](arena, sc.b)
    var conv_out = region[Float16](arena, sc.conv_out)
    var decay = region[Float16](arena, sc.decay)
    var beta = region[Float16](arena, sc.beta)
    var y = region[Float16](arena, sc.y)
    var gated = region[Float16](arena, sc.gated)
    var sh_kn = region[Float32](arena, sc.sh_kn)
    var sh_qn = region[Float32](arena, sc.sh_qn)
    var sh_dots = region[Float32](arena, sc.sh_dots)
    var attn_out = region[Float16](arena, sc.attn_out)
    var b_scratch = region[UInt8](arena, sc.b_scratch)
    var pipe = (hca_flags & PREFILL_HC_PIPE) != 0
    var conv_rel = F32Ptr(unsafe_from_address=Int(conv_pool) - conv_base)
    var rec_rel = F32Ptr(unsafe_from_address=Int(rec_pool) - rec_base)

    if sp_hc_pre(hca_flags):
        # Sequence-parallel: site A's read on this rank's rows only, into the
        # slice buffer (`moe_out`, idle until the MoE); the mixer launch follows
        # the allgather.
        global_barrier[num_cores]()
        var sl = sp_hc_slice(hca_flags, tokens, n_ranks)
        _hc_read_prefill_chunked[num_cores, hc_eps, dense_mx](
            region[Float16](arena, sc.moe_out),
            inject_a,
            hs.unsafe_offset(sl[0] * hc * hidden),
            hca_norm,
            hca_down.unsafe_bitcast[UInt8](),
            hca_up.unsafe_bitcast[UInt8](),
            hca_inject,
            arena,
            b_scratch,
            sl[1],
            hidden,
            hc,
            lowrank,
            pipe,
        )
        return
    if not sp_hc_on(hca_flags):
        _hc_read_prefill_chunked[num_cores, hc_eps, dense_mx](
            x_a,
            inject_a,
            hs,
            hca_norm,
            hca_down.unsafe_bitcast[UInt8](),
            hca_up.unsafe_bitcast[UInt8](),
            hca_inject,
            arena,
            b_scratch,
            rows,
            hidden,
            hc,
            lowrank,
            pipe,
        )
    # One-A multi-B: the four projections as one sweep, `x_a` packed once
    # per row tile, no barrier between them.
    comptime if dense_mx:
        matmul_hmx_multi_stage[num_cores](
            MultiSegs(
                w_qkv.unsafe_bitcast[UInt8](),
                qkv.unsafe_bitcast[UInt8](),
                conv_dim,
                1,
                w_z.unsafe_bitcast[UInt8](),
                z.unsafe_bitcast[UInt8](),
                value_dim,
                1,
                w_a.unsafe_bitcast[UInt8](),
                a.unsafe_bitcast[UInt8](),
                nv,
                0,
                w_b.unsafe_bitcast[UInt8](),
                b.unsafe_bitcast[UInt8](),
                nv,
                0,
            ),
            x_a.unsafe_bitcast[UInt8](),
            rows,
            hidden,
        )
        global_barrier[num_cores]()
    else:
        # The four GEMMs share `b_scratch`: a global barrier between two.
        gemm_fp16_stage[num_cores](
            qkv, x_a, w_qkv, b_scratch, rows, hidden, conv_dim
        )
        global_barrier[num_cores]()
        gemm_fp16_stage[num_cores](
            z, x_a, w_z, b_scratch, rows, hidden, value_dim
        )
        global_barrier[num_cores]()
        gemm_fp16_stage[num_cores](a, x_a, w_a, b_scratch, rows, hidden, nv)
        global_barrier[num_cores]()
        gemm_fp16_stage[num_cores](b, x_a, w_b, b_scratch, rows, hidden, nv)
        global_barrier[num_cores]()
    _gated_delta_conv1d_kernel[True, num_cores, deferred=state_deferred](
        conv_out,
        qkv,
        conv_w,
        conv_rel,
        conv_rows,
        row_offsets,
        batch,
        conv_dim,
        conv_pool_channels(conv_dim),
        conv_elems,
    )
    global_barrier[num_cores]()
    _gdn_prefill_gates_stage[num_cores](
        conv_out, decay, beta, a, b, dt_bias, a_log, rows, conv_dim, nv, pipe
    )
    global_barrier[num_cores]()
    gdn_chunk_shared_body[num_cores](
        conv_out,
        sh_kn,
        sh_qn,
        sh_dots,
        row_offsets,
        batch,
        nk,
        nk * _HEAD_DIM,
        conv_dim,
        sc.sh_rows,
    )
    global_barrier[num_cores]()
    gdn_chunk_body[num_cores, deferred=state_deferred](
        y,
        conv_out,
        decay,
        beta,
        rec_rel,
        rec_rows,
        row_offsets,
        batch,
        nv,
        nk,
        nk * _HEAD_DIM,
        conv_dim,
        sh_kn,
        sh_qn,
        sh_dots,
        sc.sh_rows,
        state_elems=rec_elems,
    )
    global_barrier[num_cores]()
    gdn_gated_norm_body[num_cores](
        y, z, norm_w, gated, rows, nv, _HEAD_DIM, norm_eps
    )
    global_barrier[num_cores]()
    comptime if dense_mx:
        gemm_mxfp8_stage[num_cores, True](
            attn_out,
            gated,
            w_out.unsafe_bitcast[UInt8](),
            rows,
            value_dim,
            hidden,
        )
    else:
        gemm_fp16_stage[num_cores](
            attn_out, gated, w_out, b_scratch, rows, value_dim, hidden
        )


@inline(.never)
def qwen4_exp_gdn_layer_prefill_a_kernel_packed[
    num_cores: Int,
    TOP_K: Int,
    hc_eps: Float32,
    norm_eps: Float32,
    lwf: Int = 0,
    state_deferred: Bool = False,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hca_norm: F16Ptr,
    hca_down: F16Ptr,
    hca_up: F16Ptr,
    hca_inject: F16Ptr,
    w_qkv: F16Ptr,
    w_z: F16Ptr,
    w_a: F16Ptr,
    w_b: F16Ptr,
    conv_w: F16Ptr,
    dt_bias: F16Ptr,
    a_log: F16Ptr,
    norm_w: F16Ptr,
    conv_pool: F32Ptr,
    conv_rows: U32Ptr,
    rec_pool: F32Ptr,
    rec_rows: U32Ptr,
    row_offsets: U32Ptr,
    w_out: F16Ptr,
    hcb_norm: F16Ptr,
    hcb_down: F16Ptr,
    hcb_up: F16Ptr,
    hcb_inject: F16Ptr,
    gate_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    nv: Int,
    nk: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    hca_flags: Int,
    conv_base: Int,
    rec_base: Int,
    conv_elems: Int,
    rec_elems: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Packed-launch entry: `fix` rebases the pointer arguments."""
    var raw = StaticTuple[Int, 34](
        Int(out_hs),
        Int(hs),
        Int(arena),
        Int(hca_norm),
        Int(hca_down),
        Int(hca_up),
        Int(hca_inject),
        Int(w_qkv),
        Int(w_z),
        Int(w_a),
        Int(w_b),
        Int(conv_w),
        Int(dt_bias),
        Int(a_log),
        Int(norm_w),
        Int(conv_pool),
        Int(conv_rows),
        Int(rec_pool),
        Int(rec_rows),
        Int(row_offsets),
        Int(w_out),
        Int(hcb_norm),
        Int(hcb_down),
        Int(hcb_up),
        Int(hcb_inject),
        Int(gate_w),
        Int(sh_gate),
        Int(sh_up),
        Int(sh_down),
        Int(sh_scale),
        Int(w_gate_up),
        Int(w_down),
        Int(w_sh_gate_up),
        Int(next_hca_down),
    )
    qwen4_exp_gdn_layer_prefill_a_kernel[
        num_cores,
        TOP_K,
        hc_eps,
        norm_eps,
        lwf,
        state_deferred,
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
        layer_ptr[Float32](raw, fix, 15),
        layer_ptr[UInt32](raw, fix, 16),
        layer_ptr[Float32](raw, fix, 17),
        layer_ptr[UInt32](raw, fix, 18),
        layer_ptr[UInt32](raw, fix, 19),
        layer_ptr[Float16](raw, fix, 20),
        layer_ptr[Float16](raw, fix, 21),
        layer_ptr[Float16](raw, fix, 22),
        layer_ptr[Float16](raw, fix, 23),
        layer_ptr[Float16](raw, fix, 24),
        layer_ptr[Float16](raw, fix, 25),
        layer_ptr[Float16](raw, fix, 26),
        layer_ptr[Float16](raw, fix, 27),
        layer_ptr[Float16](raw, fix, 28),
        layer_ptr[Float16](raw, fix, 29),
        layer_ptr[UInt8](raw, fix, 30),
        layer_ptr[UInt8](raw, fix, 31),
        layer_ptr[UInt8](raw, fix, 32),
        layer_ptr[Float16](raw, fix, 33),
        hidden,
        hc,
        lowrank,
        nv,
        nk,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        rows_cap,
        hca_flags,
        conv_base,
        rec_base,
        conv_elems,
        rec_elems,
        data,
        tcm,
        signals,
    )


@inline(.never)
def qwen4_exp_gdn_layer_prefill_b_kernel[
    num_cores: Int,
    TOP_K: Int,
    hc_eps: Float32,
    norm_eps: Float32,
    skip_moe: Bool = False,
    moe_stop: Int = 6,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hca_norm: F16Ptr,
    hca_down: F16Ptr,
    hca_up: F16Ptr,
    hca_inject: F16Ptr,
    w_qkv: F16Ptr,
    w_z: F16Ptr,
    w_a: F16Ptr,
    w_b: F16Ptr,
    conv_w: F16Ptr,
    dt_bias: F16Ptr,
    a_log: F16Ptr,
    norm_w: F16Ptr,
    conv_pool: F32Ptr,
    conv_rows: U32Ptr,
    rec_pool: F32Ptr,
    rec_rows: U32Ptr,
    row_offsets: U32Ptr,
    w_out: F16Ptr,
    hcb_norm: F16Ptr,
    hcb_down: F16Ptr,
    hcb_up: F16Ptr,
    hcb_inject: F16Ptr,
    gate_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    nv: Int,
    nk: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    prefill_flags: Int,
    moe_plan0: Int,
    moe_plan1: Int,
    moe_plan2: Int,
    moe_plan3: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The prefill MoE half: site A write from the allreduced `ar_out`, site B
    read, the MoE partial into `moe_out`. Site B reuses site A's scratch: the
    write has run (a global barrier) before the read overwrites it."""
    comptime dense_mx = (lwf & WF_DENSE_MX8) != 0
    comptime shared_mx8 = (lwf & WF_SHARED_MX8) != 0
    var rows = tokens
    var conv_dim = 2 * nk * _HEAD_DIM + nv * _HEAD_DIM
    var value_dim = nv * _HEAD_DIM
    var b_bytes = _prefill_b_scratch_bytes(
        rows_cap, hidden, hc, lowrank, conv_dim, value_dim, nv
    )
    var sc = GdnPrefillScratch(
        rows_cap,
        TOP_K,
        hidden,
        hc,
        lowrank,
        E,
        moe_dim,
        shared_dim,
        conv_dim,
        value_dim,
        nv,
        b_bytes,
    )
    var x_b = region[Float16](arena, sc.x)
    var inject = region[Float16](arena, sc.inject)
    var ar_out = region[Float16](arena, sc.ar_out)
    # The state after site A's write goes straight into `out_hs`.
    var mid_hs = out_hs
    var moe_out = region[Float16](arena, sc.moe_out)
    var moe_arena = arena.unsafe_offset(sc.moe_arena)
    var b_scratch = region[UInt8](arena, sc.b_scratch)

    # Site A's inject dots are in `inject`: the write consumes them before
    # the site B read overwrites them.
    if sp_hc_pre(prefill_flags):
        # Sequence-parallel: site A's write from the reduce-scattered `ar_out`
        # and site B's read, on this rank's rows; `moe_out` holds the slice.
        var sl = sp_hc_slice(prefill_flags, tokens, n_ranks)
        var off = sl[0] * hc * hidden
        hc_write_body[num_cores](
            mid_hs.unsafe_offset(off),
            hs.unsafe_offset(off),
            ar_out,
            inject,
            sl[1],
            hidden,
            hc,
        )
        global_barrier[num_cores]()
        _hc_read_prefill_chunked[num_cores, hc_eps, dense_mx](
            moe_out,
            inject,
            mid_hs.unsafe_offset(off),
            hcb_norm,
            hcb_down.unsafe_bitcast[UInt8](),
            hcb_up.unsafe_bitcast[UInt8](),
            hcb_inject,
            arena,
            b_scratch,
            sl[1],
            hidden,
            hc,
            lowrank,
            (prefill_flags & PREFILL_HC_PIPE) != 0,
        )
        return
    if not sp_hc_on(prefill_flags):
        hc_write_body[num_cores](mid_hs, hs, ar_out, inject, rows, hidden, hc)
        global_barrier[num_cores]()
        _hc_read_prefill_chunked[num_cores, hc_eps, dense_mx](
            x_b,
            inject,
            mid_hs,
            hcb_norm,
            hcb_down.unsafe_bitcast[UInt8](),
            hcb_up.unsafe_bitcast[UInt8](),
            hcb_inject,
            arena,
            b_scratch,
            rows,
            hidden,
            hc,
            lowrank,
            (prefill_flags & PREFILL_HC_PIPE) != 0,
        )
    # Debug only (`ar_stage == 2`): no MoE, so the prefill timing splits.
    comptime if not skip_moe:
        var run_old = True
        comptime if shared_mx8:
            if (prefill_flags & MOE_PREFILL_MEGA_BIT) != 0:
                run_old = False
                qwen4_exp_moe_prefill_mega_body[
                    num_cores, TOP_K, moe_stop, w_e == FFN_W_MXFP4
                ](
                    moe_out,
                    moe_arena,
                    x_b,
                    gate_w,
                    sh_gate,
                    sh_down,
                    sh_scale,
                    w_gate_up,
                    w_down,
                    rows,
                    hidden,
                    E,
                    moe_dim,
                    shared_dim,
                    moe_plan0,
                    moe_plan1,
                    moe_plan2,
                    moe_plan3,
                    (prefill_flags & MOE_PREFILL_ROLES_BIT) != 0,
                )
        if run_old:
            qwen4_exp_moe_prefill_body[
                num_cores, TOP_K, moe_stop, w_e == FFN_W_MXFP4, shared_mx8
            ](
                moe_out,
                moe_arena,
                x_b,
                gate_w,
                sh_gate,
                sh_up,
                sh_down,
                sh_scale,
                w_gate_up,
                w_down,
                rows,
                hidden,
                E,
                moe_dim,
                shared_dim,
                (prefill_flags & MOE_PREFILL_V2_BIT) != 0,
            )


@inline(.never)
def qwen4_exp_gdn_layer_prefill_b_kernel_packed[
    num_cores: Int,
    TOP_K: Int,
    hc_eps: Float32,
    norm_eps: Float32,
    skip_moe: Bool = False,
    moe_stop: Int = 6,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hca_norm: F16Ptr,
    hca_down: F16Ptr,
    hca_up: F16Ptr,
    hca_inject: F16Ptr,
    w_qkv: F16Ptr,
    w_z: F16Ptr,
    w_a: F16Ptr,
    w_b: F16Ptr,
    conv_w: F16Ptr,
    dt_bias: F16Ptr,
    a_log: F16Ptr,
    norm_w: F16Ptr,
    conv_pool: F32Ptr,
    conv_rows: U32Ptr,
    rec_pool: F32Ptr,
    rec_rows: U32Ptr,
    row_offsets: U32Ptr,
    w_out: F16Ptr,
    hcb_norm: F16Ptr,
    hcb_down: F16Ptr,
    hcb_up: F16Ptr,
    hcb_inject: F16Ptr,
    gate_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    nv: Int,
    nk: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    prefill_flags: Int,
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
    var raw = StaticTuple[Int, 34](
        Int(out_hs),
        Int(hs),
        Int(arena),
        Int(hca_norm),
        Int(hca_down),
        Int(hca_up),
        Int(hca_inject),
        Int(w_qkv),
        Int(w_z),
        Int(w_a),
        Int(w_b),
        Int(conv_w),
        Int(dt_bias),
        Int(a_log),
        Int(norm_w),
        Int(conv_pool),
        Int(conv_rows),
        Int(rec_pool),
        Int(rec_rows),
        Int(row_offsets),
        Int(w_out),
        Int(hcb_norm),
        Int(hcb_down),
        Int(hcb_up),
        Int(hcb_inject),
        Int(gate_w),
        Int(sh_gate),
        Int(sh_up),
        Int(sh_down),
        Int(sh_scale),
        Int(w_gate_up),
        Int(w_down),
        Int(w_sh_gate_up),
        Int(next_hca_down),
    )
    qwen4_exp_gdn_layer_prefill_b_kernel[
        num_cores,
        TOP_K,
        hc_eps,
        norm_eps,
        skip_moe,
        moe_stop,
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
        layer_ptr[Float32](raw, fix, 15),
        layer_ptr[UInt32](raw, fix, 16),
        layer_ptr[Float32](raw, fix, 17),
        layer_ptr[UInt32](raw, fix, 18),
        layer_ptr[UInt32](raw, fix, 19),
        layer_ptr[Float16](raw, fix, 20),
        layer_ptr[Float16](raw, fix, 21),
        layer_ptr[Float16](raw, fix, 22),
        layer_ptr[Float16](raw, fix, 23),
        layer_ptr[Float16](raw, fix, 24),
        layer_ptr[Float16](raw, fix, 25),
        layer_ptr[Float16](raw, fix, 26),
        layer_ptr[Float16](raw, fix, 27),
        layer_ptr[Float16](raw, fix, 28),
        layer_ptr[Float16](raw, fix, 29),
        layer_ptr[UInt8](raw, fix, 30),
        layer_ptr[UInt8](raw, fix, 31),
        layer_ptr[UInt8](raw, fix, 32),
        layer_ptr[Float16](raw, fix, 33),
        hidden,
        hc,
        lowrank,
        nv,
        nk,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        rows_cap,
        prefill_flags,
        moe_plan0,
        moe_plan1,
        moe_plan2,
        moe_plan3,
        data,
        tcm,
        signals,
    )


@inline(.never)
def qwen4_exp_gdn_layer_prefill_c_kernel[
    num_cores: Int,
    TOP_K: Int,
    hc_eps: Float32,
    norm_eps: Float32,
    skip_moe: Bool = False,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hca_norm: F16Ptr,
    hca_down: F16Ptr,
    hca_up: F16Ptr,
    hca_inject: F16Ptr,
    w_qkv: F16Ptr,
    w_z: F16Ptr,
    w_a: F16Ptr,
    w_b: F16Ptr,
    conv_w: F16Ptr,
    dt_bias: F16Ptr,
    a_log: F16Ptr,
    norm_w: F16Ptr,
    conv_pool: F32Ptr,
    conv_rows: U32Ptr,
    rec_pool: F32Ptr,
    rec_rows: U32Ptr,
    row_offsets: U32Ptr,
    w_out: F16Ptr,
    hcb_norm: F16Ptr,
    hcb_down: F16Ptr,
    hcb_up: F16Ptr,
    hcb_inject: F16Ptr,
    gate_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    nv: Int,
    nk: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    hca_flags: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """The prefill write half: site B write, in place: `out_hs += 2 sigmoid(inject / hc) * moe_ar`
    (`out_hs` holds the state after site A's write)."""
    var conv_dim = 2 * nk * _HEAD_DIM + nv * _HEAD_DIM
    var value_dim = nv * _HEAD_DIM
    var b_bytes = _prefill_b_scratch_bytes(
        rows_cap, hidden, hc, lowrank, conv_dim, value_dim, nv
    )
    var sc = GdnPrefillScratch(
        rows_cap,
        TOP_K,
        hidden,
        hc,
        lowrank,
        E,
        moe_dim,
        shared_dim,
        conv_dim,
        value_dim,
        nv,
        b_bytes,
    )
    var inject = region[Float16](arena, sc.inject)
    var moe_ar = region[Float16](arena, sc.moe_ar)
    if sp_hc_on(hca_flags):
        # Sequence-parallel: site B's write on this rank's rows, reading the
        # reduce-scattered `moe_ar`; the last layer writes only the slice's last
        # row, to the staging region past the layout.
        var sl = sp_hc_slice(hca_flags, tokens, n_ranks)
        var off = sl[0] * hc * hidden
        if sp_hc_last(hca_flags):
            # Only the slice's last row is gathered (see the launcher).
            var r = sl[1] - 1
            hc_write_body[num_cores](
                region[Float16](arena, sc.total),
                out_hs.unsafe_offset(off + r * hc * hidden),
                moe_ar.unsafe_offset(r * hidden),
                inject.unsafe_offset(r * hc),
                1,
                hidden,
                hc,
            )
        else:
            hc_write_body[num_cores](
                out_hs.unsafe_offset(off),
                out_hs.unsafe_offset(off),
                moe_ar,
                inject,
                sl[1],
                hidden,
                hc,
            )
        global_barrier[num_cores]()
        return
    comptime if skip_moe:
        # Debug only (`ar_stage == 2`): `out_hs` already holds the state
        # after site A's write (the prefill MoE half wrote it there).
        pass
    else:
        hc_write_body[num_cores](
            out_hs, out_hs, moe_ar, inject, tokens, hidden, hc
        )


@inline(.never)
def qwen4_exp_gdn_layer_prefill_c_kernel_packed[
    num_cores: Int,
    TOP_K: Int,
    hc_eps: Float32,
    norm_eps: Float32,
    skip_moe: Bool = False,
](
    out_hs: F16Ptr,
    hs: F16Ptr,
    arena: U8Ptr,
    hca_norm: F16Ptr,
    hca_down: F16Ptr,
    hca_up: F16Ptr,
    hca_inject: F16Ptr,
    w_qkv: F16Ptr,
    w_z: F16Ptr,
    w_a: F16Ptr,
    w_b: F16Ptr,
    conv_w: F16Ptr,
    dt_bias: F16Ptr,
    a_log: F16Ptr,
    norm_w: F16Ptr,
    conv_pool: F32Ptr,
    conv_rows: U32Ptr,
    rec_pool: F32Ptr,
    rec_rows: U32Ptr,
    row_offsets: U32Ptr,
    w_out: F16Ptr,
    hcb_norm: F16Ptr,
    hcb_down: F16Ptr,
    hcb_up: F16Ptr,
    hcb_inject: F16Ptr,
    gate_w: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    next_hca_down: F16Ptr,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    nv: Int,
    nk: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    rows_cap: Int,
    hca_flags: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Packed-launch entry: `fix` rebases the pointer arguments."""
    var raw = StaticTuple[Int, 34](
        Int(out_hs),
        Int(hs),
        Int(arena),
        Int(hca_norm),
        Int(hca_down),
        Int(hca_up),
        Int(hca_inject),
        Int(w_qkv),
        Int(w_z),
        Int(w_a),
        Int(w_b),
        Int(conv_w),
        Int(dt_bias),
        Int(a_log),
        Int(norm_w),
        Int(conv_pool),
        Int(conv_rows),
        Int(rec_pool),
        Int(rec_rows),
        Int(row_offsets),
        Int(w_out),
        Int(hcb_norm),
        Int(hcb_down),
        Int(hcb_up),
        Int(hcb_inject),
        Int(gate_w),
        Int(sh_gate),
        Int(sh_up),
        Int(sh_down),
        Int(sh_scale),
        Int(w_gate_up),
        Int(w_down),
        Int(w_sh_gate_up),
        Int(next_hca_down),
    )
    qwen4_exp_gdn_layer_prefill_c_kernel[
        num_cores,
        TOP_K,
        hc_eps,
        norm_eps,
        skip_moe,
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
        layer_ptr[Float32](raw, fix, 15),
        layer_ptr[UInt32](raw, fix, 16),
        layer_ptr[Float32](raw, fix, 17),
        layer_ptr[UInt32](raw, fix, 18),
        layer_ptr[UInt32](raw, fix, 19),
        layer_ptr[Float16](raw, fix, 20),
        layer_ptr[Float16](raw, fix, 21),
        layer_ptr[Float16](raw, fix, 22),
        layer_ptr[Float16](raw, fix, 23),
        layer_ptr[Float16](raw, fix, 24),
        layer_ptr[Float16](raw, fix, 25),
        layer_ptr[Float16](raw, fix, 26),
        layer_ptr[Float16](raw, fix, 27),
        layer_ptr[Float16](raw, fix, 28),
        layer_ptr[Float16](raw, fix, 29),
        layer_ptr[UInt8](raw, fix, 30),
        layer_ptr[UInt8](raw, fix, 31),
        layer_ptr[UInt8](raw, fix, 32),
        layer_ptr[Float16](raw, fix, 33),
        hidden,
        hc,
        lowrank,
        nv,
        nk,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        rows_cap,
        hca_flags,
        data,
        tcm,
        signals,
    )


# ---------------------------------------------------------------------------
# Host side.


comptime _CONV_POOL_PTR: Int = 15
"""The `conv_pool` slot among the kernels' pointer arguments."""
comptime _REC_POOL_PTR: Int = 17
"""The `rec_pool` slot among the kernels' pointer arguments."""


@fieldwise_init
struct GdnPoolWindow(TrivialRegisterPassable):
    """The `(delta, length)` byte window of each state pool a launch maps
    (`launch_slice.window_slot`). A zero length means the whole pool."""

    var conv_delta: Int
    var conv_len: Int
    var rec_delta: Int
    var rec_len: Int

    @staticmethod
    def whole() -> Self:
        return Self(0, 0, 0, 0)

    def active(self) -> Bool:
        return self.conv_len > 0 and self.rec_len > 0


def _check_gdn_layer[
    name: StaticString, TOP_K: Int
](
    tokens: Int,
    batch: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    nv: Int,
    nk: Int,
    kd: Int,
    vd: Int,
    n_ranks: Int,
) raises:
    """Raises on a configuration the layer op does not take (R4: no one-rank
    launch)."""
    if n_ranks < 2:
        raise Error(name, ": needs at least two ranks, got ", n_ranks)
    _ar_require_pow2[name](n_ranks)
    if kd != _HEAD_DIM or vd != _HEAD_DIM:
        raise Error(name, ": only 128-wide key and value heads")
    if tokens < 1 or tokens > _MAX_FORWARD_TOKENS:
        raise Error(name, ": tokens out of range: ", tokens)
    if batch < 1 or hc < 1 or nk < 1 or nv < nk or nv % nk != 0:
        raise Error(name, ": bad batch or head counts")
    if hidden % 64 != 0 or lowrank % 64 != 0:
        raise Error(name, ": hidden and lowrank must be multiples of 64")
    if tokens == batch and tokens <= QWEN4_EXP_MOE_MAX_ROWS:
        # The T4 core's VTCM stays below the resident slots (its key heads'
        # windows are in `WIN_SLOT`, sized in `vtcm_map.mojo`); the kernel runs
        # one row group at a time.
        var group = min(tokens, qwen4_exp_moe_max_rows[TOP_K])
        var bound = decode_core_cols_bounds[_HEAD_DIM, _LAYER_CORES](group, nv)
        var needed = decode_core_cols_vtcm_bytes[_HEAD_DIM, _HEAD_DIM](
            bound[0], bound[1], bound[2]
        )
        if needed > RESIDENT_BASE:
            raise Error(name, ": the decode core's VTCM reaches WIN_SLOT")


def _gdn_enqueue[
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
    """One launch: through `enqueue_layer_extents` with the windows and the
    deferred slots, else `enqueue_layer`; `packed_kernel` per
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


def _gdn_decode_launch[
    TOP_K: Int,
    hc_eps: Float32,
    norm_eps: Float32,
    ar_stage: Int,
    moe_impl: Int,
    w_e: Int,
    lwf: Int,
    wide: Bool,
    state_deferred: Bool,
](
    ctx: DeviceContext,
    mut all_ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR],
    deltas: StaticTuple[UInt64, _NPTR],
    lengths: StaticTuple[UInt64, _NPTR],
    deferred: StaticTuple[Bool, _NPTR],
    windowed: Bool,
    conv_bias: Int,
    rec_bias: Int,
    conv_elems: Int,
    rec_elems: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
    nv: Int,
    nk: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    rank: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    hca_flags: Int,
) raises:
    """The decode launch of `_gdn_layer_launch`: the arena (the row-wide
    layout with `wide`), the ints and the kernel."""
    var conv_dim = 2 * nk * _HEAD_DIM + nv * _HEAD_DIM
    var value_dim = nv * _HEAD_DIM
    var arena = dragonfly_layer_decode_arena(
        ctx,
        "GDN",
        GdnDecodeScratch(
            qwen4_exp_moe_max_rows[TOP_K],
            TOP_K,
            hidden,
            hc,
            lowrank,
            E,
            moe_dim,
            shared_dim,
            conv_dim,
            value_dim,
            nv,
            moe_impl == 1 or (lwf & WF_SHARED_MX8) != 0,
            moe_impl == 1,
            QWEN4_EXP_MOE_MAX_ROWS if hc_once_for[lwf] else 0,
            wide,
        ).total
        # The stamps' slot region follows the scratch (decode kernel only).
        + (GLM53_TRACE_BYTES if DRAGONFLY_LAYER_STAMP else 0),
    )
    all_ptrs[_ARENA_PTR] = (
        arena.unsafe_ptr().as_unsafe_any_origin().unsafe_bitcast[NoneType]()
    )
    var ints = StaticTuple[Int, _NINT_DECODE](
        hidden,
        hc,
        lowrank,
        nv,
        nk,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        qwen4_exp_moe_max_rows[TOP_K],
        hca_flags,
        conv_bias,
        rec_bias,
        conv_elems,
        rec_elems,
    )
    comptime kernel = qwen4_exp_gdn_layer_kernel[
        _LAYER_CORES,
        TOP_K,
        hc_eps,
        norm_eps,
        ar_stage,
        moe_impl,
        w_e,
        lwf,
        wide,
        state_deferred,
    ]
    comptime kernel_p = qwen4_exp_gdn_layer_kernel_packed[
        _LAYER_CORES,
        TOP_K,
        hc_eps,
        norm_eps,
        ar_stage,
        moe_impl,
        w_e,
        lwf,
        wide,
        state_deferred,
    ]
    _gdn_enqueue[kernel, kernel_p](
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


def _gdn_layer_launch[
    TOP_K: Int,
    hc_eps: Float32,
    norm_eps: Float32,
    ar_stage: Int,
    moe_impl: Int = 0,
    map_slice: Int = 0,
    w_e: Int = FFN_W_MXFP6,
    lwf: Int = 0,
    sp_last: Bool = False,
    sp_hc: Bool = False,
    state_deferred: Bool = False,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR],
    hidden: Int,
    hc: Int,
    lowrank: Int,
    nv: Int,
    nk: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    rank: Int,
    n_ranks: Int,
    tokens: Int,
    batch: Int,
    hca_flags: Int,
    pool_window: GdnPoolWindow,
    conv_elems: Int = 0,
    rec_elems: Int = 0,
) raises:
    """Allocates the arena, fills its slot and launches: the decode kernel, or
    the prefill kernels with the 2-stage allreduce between them."""
    var conv_dim = 2 * nk * _HEAD_DIM + nv * _HEAD_DIM
    var value_dim = nv * _HEAD_DIM
    var all_ptrs = ptrs
    var deltas = StaticTuple[UInt64, _NPTR](fill=0)
    var lengths = StaticTuple[UInt64, _NPTR](fill=0)
    if pool_window.active():
        deltas[_CONV_POOL_PTR] = UInt64(pool_window.conv_delta)
        lengths[_CONV_POOL_PTR] = UInt64(pool_window.conv_len)
        deltas[_REC_POOL_PTR] = UInt64(pool_window.rec_delta)
        lengths[_REC_POOL_PTR] = UInt64(pool_window.rec_len)
        var shrinks = windows_shrink_map(ctx, ptrs, deltas, lengths)
        comptime if map_slice >= 2:
            print(
                "[qwen4_exp.gdn_layer] map_slice rank=",
                rank,
                " windowed=",
                shrinks,
                " conv +",
                pool_window.conv_delta,
                "/",
                pool_window.conv_len,
                " rec +",
                pool_window.rec_delta,
                "/",
                pool_window.rec_len,
                sep="",
            )
        if not shrinks:
            deltas = StaticTuple[UInt64, _NPTR](fill=0)
            lengths = StaticTuple[UInt64, _NPTR](fill=0)
    # A deferred state maps no window: the kernels map the rows they touch.
    var deferred = StaticTuple[Bool, _NPTR](fill=False)
    comptime if state_deferred:
        deltas = StaticTuple[UInt64, _NPTR](fill=0)
        lengths = StaticTuple[UInt64, _NPTR](fill=0)
        deferred[_CONV_POOL_PTR] = True
        deferred[_REC_POOL_PTR] = True
    var windowed = state_deferred or lengths[_CONV_POOL_PTR] != 0
    var conv_bias = Int(deltas[_CONV_POOL_PTR])
    var rec_bias = Int(deltas[_REC_POOL_PTR])
    if tokens == batch and tokens <= QWEN4_EXP_MOE_MAX_ROWS:
        # Past one row group, with an HMX arm, the row-wide kernel (its own
        # arena layout); the narrow kernel is the unchanged group flow.
        var wide = False
        comptime if hc_once_for[lwf]:
            wide = tokens > qwen4_exp_moe_max_rows[TOP_K] and any_hmx_arm(
                tokens
            )
        if wide:
            _gdn_decode_launch[
                TOP_K,
                hc_eps,
                norm_eps,
                ar_stage,
                moe_impl,
                w_e,
                lwf,
                hc_once_for[lwf],
                state_deferred,
            ](
                ctx,
                all_ptrs,
                deltas,
                lengths,
                deferred,
                windowed,
                conv_bias,
                rec_bias,
                conv_elems,
                rec_elems,
                hidden,
                hc,
                lowrank,
                nv,
                nk,
                E,
                moe_dim,
                shared_dim,
                rank,
                n_ranks,
                tokens,
                batch,
                hca_flags,
            )
        else:
            _gdn_decode_launch[
                TOP_K,
                hc_eps,
                norm_eps,
                ar_stage,
                moe_impl,
                w_e,
                lwf,
                False,
                state_deferred,
            ](
                ctx,
                all_ptrs,
                deltas,
                lengths,
                deferred,
                windowed,
                conv_bias,
                rec_bias,
                conv_elems,
                rec_elems,
                hidden,
                hc,
                lowrank,
                nv,
                nk,
                E,
                moe_dim,
                shared_dim,
                rank,
                n_ranks,
                tokens,
                batch,
                hca_flags,
            )
        return

    # Power-of-two row classes from PREFILL_ROWS up: one arena per class is
    # kept per device (about 1.5 GB for four) and shared by every layer in
    # stream order, not a fresh one per layer that lives until retired.
    var rows_cap = prefill_row_class(tokens)
    var b_bytes = _prefill_b_scratch_bytes(
        rows_cap, hidden, hc, lowrank, conv_dim, value_dim, nv
    )
    var sc = GdnPrefillScratch(
        rows_cap,
        TOP_K,
        hidden,
        hc,
        lowrank,
        E,
        moe_dim,
        shared_dim,
        conv_dim,
        value_dim,
        nv,
        b_bytes,
    )
    # Every arena of the row class holds the SP staging region past the layout
    # (SP launch or not), so a class keeps one size; only the last layer uses it.
    var sp = (
        sp_hc
        and ar_stage <= 1
        and qwen4_exp_sp_hc_active(ctx, rank, tokens, batch, hidden, n_ranks)
    )
    var arena = dragonfly_layer_decode_arena(
        ctx,
        "GDN_PF",
        sp_hc_arena_bytes(
            sc.total, sp_hc and ar_stage <= 1, rows_cap, n_ranks, hc, hidden
        ),
    )
    var base = arena.unsafe_ptr().as_unsafe_any_origin().unsafe_bitcast[UInt8]()
    all_ptrs[_ARENA_PTR] = base.unsafe_bitcast[NoneType]()
    var ints = StaticTuple[Int, _NINT](
        hidden,
        hc,
        lowrank,
        nv,
        nk,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        rows_cap,
        moe_prefill_v2_flags() | moe_prefill_mega_flags() | PREFILL_HC_PIPE,
    )
    # The MoE half's FFN Mega tile words, from the host's selector, for the
    # kernel that runs it (zeros when that arm is off or the shared expert is
    # not an MXFP8 grid, which it needs).
    var mega_plan = StaticTuple[Int, 4](fill=0)
    comptime if (lwf & WF_SHARED_MX8) != 0:
        if (ints[_NINT - 1] & MOE_PREFILL_MEGA_BIT) != 0:
            mega_plan = qwen_mega_plan(
                hidden, moe_dim, shared_dim, TOP_K, tokens, w_e == FFN_W_MXFP4
            )
    var ints_a = StaticTuple[Int, _NINT_DECODE](
        hidden,
        hc,
        lowrank,
        nv,
        nk,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        rows_cap,
        ints[_NINT - 1],
        conv_bias,
        rec_bias,
        conv_elems,
        rec_elems,
    )
    var ints_b = StaticTuple[Int, _NINT + 4](
        hidden,
        hc,
        lowrank,
        nv,
        nk,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        tokens,
        batch,
        rows_cap,
        ints[_NINT - 1],
        mega_plan[0],
        mega_plan[1],
        mega_plan[2],
        mega_plan[3],
    )
    comptime kernel_a = qwen4_exp_gdn_layer_prefill_a_kernel[
        _LAYER_CORES, TOP_K, hc_eps, norm_eps, lwf, state_deferred
    ]
    # ar_stage 12/13/14 (debug timing): the MoE body stops after stage 2/3/4.
    comptime kernel_b = qwen4_exp_gdn_layer_prefill_b_kernel[
        _LAYER_CORES,
        TOP_K,
        hc_eps,
        norm_eps,
        ar_stage == 2,
        (ar_stage - 10) if (ar_stage >= 12 and ar_stage <= 14) else 6,
        w_e,
        lwf,
    ]
    comptime kernel_c = qwen4_exp_gdn_layer_prefill_c_kernel[
        _LAYER_CORES, TOP_K, hc_eps, norm_eps, ar_stage == 2
    ]
    comptime kernel_a_p = qwen4_exp_gdn_layer_prefill_a_kernel_packed[
        _LAYER_CORES, TOP_K, hc_eps, norm_eps, lwf, state_deferred
    ]
    comptime kernel_b_p = qwen4_exp_gdn_layer_prefill_b_kernel_packed[
        _LAYER_CORES,
        TOP_K,
        hc_eps,
        norm_eps,
        ar_stage == 2,
        (ar_stage - 10) if (ar_stage >= 12 and ar_stage <= 14) else 6,
        w_e,
        lwf,
    ]
    comptime kernel_c_p = qwen4_exp_gdn_layer_prefill_c_kernel_packed[
        _LAYER_CORES, TOP_K, hc_eps, norm_eps, ar_stage == 2
    ]
    var count = tokens * hidden
    # Passed to both reduces.
    var ar_balance = qwen4_exp_ar_balanced()
    var ar_slot = qwen4_exp_ar_slot_elems()
    if sp:
        # Sequence-parallel layer: the HC sites run on P rows between a
        # reduce-scatter and an allgather; the mixer and the MoE on all rows.
        var flag_i = _NINT - 1
        var a_pre = ints_a
        a_pre[flag_i] = ints_a[flag_i] | sp_hc_flags(True, False, rank)
        var a_mix = ints_a
        a_mix[flag_i] = ints_a[flag_i] | sp_hc_flags(False, False, rank)
        var b_pre = ints_b
        b_pre[flag_i] = ints_b[flag_i] | sp_hc_flags(True, False, rank)
        var b_moe = ints_b
        b_moe[flag_i] = ints_b[flag_i] | sp_hc_flags(False, False, rank)
        var c_sp = ints
        c_sp[flag_i] = ints[flag_i] | sp_hc_flags(False, sp_last, rank)
        var p_x = base.unsafe_offset(sc.x).unsafe_bitcast[NoneType]()
        var p_slice = base.unsafe_offset(sc.moe_out).unsafe_bitcast[NoneType]()
        _gdn_enqueue[kernel_a, kernel_a_p](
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
        _gdn_enqueue[kernel_a, kernel_a_p](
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
            base.unsafe_offset(sc.attn_out).unsafe_bitcast[NoneType](),
            tokens,
            hidden,
        )
        _gdn_enqueue[kernel_b, kernel_b_p](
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
        _gdn_enqueue[kernel_b, kernel_b_p](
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
        _gdn_enqueue[kernel_c, kernel_c_p](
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
    _gdn_enqueue[kernel_a, kernel_a_p](
        ctx,
        all_ptrs,
        ints_a,
        rank,
        n_ranks,
        windowed,
        deltas,
        lengths,
        deferred,
    )
    qwen4_exp_allreduce_2stage[_AR_DTYPE](
        ctx,
        UInt32(rank),
        UInt32(n_ranks),
        base.unsafe_offset(sc.attn_out).unsafe_bitcast[NoneType](),
        base.unsafe_offset(sc.ar_out).unsafe_bitcast[NoneType](),
        count,
        ar_slot,
        rows_cap * hidden,
        ar_balance,
    )
    _gdn_enqueue[kernel_b, kernel_b_p](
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
    _gdn_enqueue[kernel_c, kernel_c_p](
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


@extensibility.register("qwen4_exp.gdn_layer", DRAGONFLY)
struct Qwen4ExpGdnLayer:
    """One device's Gated DeltaNet decoder layer as one launch; see the module
    docstring."""

    @staticmethod
    def execute[
        top_k: Int,
        moe_dim: Int,
        rank_id: Int = 0,
        num_ranks: Int = 2,
        hc_eps: Float32 = 1e-6,
        norm_eps: Float32 = 1e-6,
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
        map_slice: Int = 0,
        sp_last: Int = 0,
        sp_hc: Int = 0,
        kv_deferred: Int = 0,
    ](
        out_hs: Some[Output & Tensor],
        hs: Some[Input & Tensor],
        hca_norm: Some[Input & Tensor],
        hca_down: Some[Input & Tensor],
        hca_up: Some[Input & Tensor],
        hca_inject: Some[Input & Tensor],
        in_proj_qkv: Some[Input & Tensor],
        in_proj_z: Some[Input & Tensor],
        in_proj_a: Some[Input & Tensor],
        in_proj_b: Some[Input & Tensor],
        conv_weight: Some[Input & Tensor],
        dt_bias: Some[Input & Tensor],
        a_log: Some[Input & Tensor],
        norm_weight: Some[Input & Tensor],
        conv_pool: Some[MutableInput & Tensor],
        conv_row_id: Some[Input & Tensor],
        recurrent_pool: Some[MutableInput & Tensor],
        recurrent_row_id: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        out_proj: Some[Input & Tensor],
        hcb_norm: Some[Input & Tensor],
        hcb_down: Some[Input & Tensor],
        hcb_up: Some[Input & Tensor],
        hcb_inject: Some[Input & Tensor],
        gate_weight: Some[Input & Tensor],
        shared_gate_proj: Some[Input & Tensor],
        shared_up_proj: Some[Input & Tensor],
        shared_down_proj: Some[Input & Tensor],
        shared_expert_gate: Some[Input & Tensor],
        experts_gate_up: Some[Input & Tensor],
        experts_down: Some[Input & Tensor],
        shared_gate_up_proj: Some[Input & Tensor],
        next_hca_down: Some[Input & Tensor],
        conv_row_host: Some[Input & Tensor],
        rec_row_host: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "qwen4_exp.gdn_layer"
        comptime assert conforms_to(type_of(out_hs), TileTensorable)
        comptime assert conforms_to(type_of(hs), TileTensorable)
        comptime assert conforms_to(type_of(hca_norm), TileTensorable)
        comptime assert conforms_to(type_of(hca_down), TileTensorable)
        comptime assert conforms_to(type_of(hca_up), TileTensorable)
        comptime assert conforms_to(type_of(hca_inject), TileTensorable)
        comptime assert conforms_to(type_of(in_proj_qkv), TileTensorable)
        comptime assert conforms_to(type_of(in_proj_z), TileTensorable)
        comptime assert conforms_to(type_of(in_proj_a), TileTensorable)
        comptime assert conforms_to(type_of(in_proj_b), TileTensorable)
        comptime assert conforms_to(type_of(conv_weight), TileTensorable)
        comptime assert conforms_to(type_of(dt_bias), TileTensorable)
        comptime assert conforms_to(type_of(a_log), TileTensorable)
        comptime assert conforms_to(type_of(norm_weight), TileTensorable)
        comptime assert conforms_to(type_of(conv_pool), TileTensorable)
        comptime assert conforms_to(type_of(conv_row_id), TileTensorable)
        comptime assert conforms_to(type_of(recurrent_pool), TileTensorable)
        comptime assert conforms_to(type_of(recurrent_row_id), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(out_proj), TileTensorable)
        comptime assert conforms_to(type_of(hcb_norm), TileTensorable)
        comptime assert conforms_to(type_of(hcb_down), TileTensorable)
        comptime assert conforms_to(type_of(hcb_up), TileTensorable)
        comptime assert conforms_to(type_of(hcb_inject), TileTensorable)
        comptime assert conforms_to(type_of(gate_weight), TileTensorable)
        comptime assert conforms_to(type_of(shared_gate_proj), TileTensorable)
        comptime assert conforms_to(type_of(shared_up_proj), TileTensorable)
        comptime assert conforms_to(type_of(shared_down_proj), TileTensorable)
        comptime assert conforms_to(type_of(shared_expert_gate), TileTensorable)
        comptime assert conforms_to(type_of(experts_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(experts_down), TileTensorable)
        comptime assert conforms_to(
            type_of(shared_gate_up_proj), TileTensorable
        )
        comptime assert conforms_to(type_of(next_hca_down), TileTensorable)
        comptime assert conforms_to(type_of(conv_row_host), TileTensorable)
        comptime assert conforms_to(type_of(rec_row_host), TileTensorable)
        comptime assert type_of(out_hs).dtype == DType.float16
        comptime assert type_of(out_hs).rank == 2
        comptime assert type_of(hs).dtype == DType.float16
        comptime assert type_of(hs).rank == 2
        comptime assert type_of(hca_norm).dtype == DType.float16
        comptime assert type_of(hca_norm).rank == 1
        comptime assert type_of(hca_down).dtype == dense_dtype
        comptime assert type_of(hca_down).rank == 2
        comptime assert type_of(hca_up).dtype == dense_dtype
        comptime assert type_of(hca_up).rank == 2
        comptime assert type_of(hca_inject).dtype == DType.float16
        comptime assert type_of(hca_inject).rank == 2
        comptime assert type_of(in_proj_qkv).dtype == dense_dtype
        comptime assert type_of(in_proj_qkv).rank == 2
        comptime assert type_of(in_proj_z).dtype == dense_dtype
        comptime assert type_of(in_proj_z).rank == 2
        comptime assert type_of(in_proj_a).dtype == DType.float16
        comptime assert type_of(in_proj_a).rank == 2
        comptime assert type_of(in_proj_b).dtype == DType.float16
        comptime assert type_of(in_proj_b).rank == 2
        comptime assert type_of(conv_weight).dtype == DType.float16
        comptime assert type_of(conv_weight).rank == 2
        comptime assert type_of(dt_bias).dtype == DType.float16
        comptime assert type_of(dt_bias).rank == 1
        comptime assert type_of(a_log).dtype == DType.float16
        comptime assert type_of(a_log).rank == 1
        comptime assert type_of(norm_weight).dtype == DType.float16
        comptime assert type_of(norm_weight).rank == 1
        comptime assert type_of(conv_pool).dtype == DType.float32
        comptime assert type_of(conv_pool).rank == 3
        comptime assert type_of(conv_row_id).dtype == DType.uint32
        comptime assert type_of(conv_row_id).rank == 1
        comptime assert type_of(recurrent_pool).dtype == DType.float32
        comptime assert type_of(recurrent_pool).rank == 4
        comptime assert type_of(recurrent_row_id).dtype == DType.uint32
        comptime assert type_of(recurrent_row_id).rank == 1
        comptime assert type_of(input_row_offsets).dtype == DType.uint32
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(out_proj).dtype == dense_dtype
        comptime assert type_of(out_proj).rank == 2
        comptime assert type_of(hcb_norm).dtype == DType.float16
        comptime assert type_of(hcb_norm).rank == 1
        comptime assert type_of(hcb_down).dtype == dense_dtype
        comptime assert type_of(hcb_down).rank == 2
        comptime assert type_of(hcb_up).dtype == dense_dtype
        comptime assert type_of(hcb_up).rank == 2
        comptime assert type_of(hcb_inject).dtype == DType.float16
        comptime assert type_of(hcb_inject).rank == 2
        comptime assert type_of(gate_weight).dtype == DType.float16
        comptime assert type_of(gate_weight).rank == 2
        comptime assert type_of(shared_gate_proj).dtype == shared_dtype
        comptime assert type_of(shared_gate_proj).rank == 2
        comptime assert type_of(shared_up_proj).dtype == shared_dtype
        comptime assert type_of(shared_up_proj).rank == 2
        comptime assert type_of(shared_down_proj).dtype == shared_dtype
        comptime assert type_of(shared_down_proj).rank == 2
        comptime assert type_of(shared_expert_gate).dtype == DType.float16
        comptime assert type_of(shared_expert_gate).rank == 2
        comptime assert type_of(experts_gate_up).dtype == expert_dtype
        comptime assert type_of(experts_gate_up).rank == 3
        comptime assert type_of(experts_down).dtype == expert_dtype
        comptime assert type_of(experts_down).rank == 3
        comptime assert type_of(shared_gate_up_proj).dtype == shared_dtype
        comptime assert type_of(shared_gate_up_proj).rank == 2
        comptime assert type_of(next_hca_down).dtype == dense_dtype
        comptime assert type_of(next_hca_down).rank == 2
        comptime assert type_of(conv_row_host).dtype == DType.uint32
        comptime assert type_of(conv_row_host).rank == 1
        comptime assert type_of(rec_row_host).dtype == DType.uint32
        comptime assert type_of(rec_row_host).rank == 1
        comptime assert (
            hca_flags >= 0 and hca_flags <= 3
        ), "qwen4_exp.gdn_layer: hca_flags holds two bits"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            top_k > 0 and moe_dim > 0
        ), "qwen4_exp.gdn_layer: top_k and moe_dim must be positive"
        comptime assert (
            moe_impl == 0 or shared_dim_param > 0
        ), "qwen4_exp.gdn_layer: moe_impl=1 needs shared_dim_param"
        comptime assert w_fmt >= 0 and w_fmt <= 7, (
            "qwen4_exp.gdn_layer: w_fmt holds three bits (dense, experts,"
            " shared)"
        )
        comptime assert (
            w_fmt & WF_DENSE_MX8
        ) == 0 or lowrank_param > 0, (
            "qwen4_exp.gdn_layer: w_fmt bit 0 needs lowrank_param"
        )
        comptime assert (
            w_fmt & WF_SHARED_MX8
        ) == 0 or shared_dim_param > 0, (
            "qwen4_exp.gdn_layer: w_fmt bit 2 needs shared_dim_param"
        )
        comptime dense_mx = (w_fmt & WF_DENSE_MX8) != 0
        comptime assert (
            kv_deferred == 0 or dense_mx
        ), "qwen4_exp.gdn_layer: kv_deferred needs the MXFP8 dense weights"
        comptime assert (
            kv_deferred == 0 or map_slice == 0
        ), "qwen4_exp.gdn_layer: kv_deferred and map_slice are exclusive"
        comptime shared_mx8 = (w_fmt & WF_SHARED_MX8) != 0
        comptime expert_bytes = 1 if (w_fmt & WF_EXPERT_MX4) != 0 else 2
        comptime w_e = FFN_W_MXFP4 if (
            w_fmt & WF_EXPERT_MX4
        ) != 0 else FFN_W_MXFP6
        var tokens = Int(hs.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if tokens == 0:
            return
        var hc = Int(hca_inject.shape()[0].value())
        var hidden = Int(hs.shape()[1].value()) // hc
        var lowrank = lowrank_param if dense_mx else Int(
            hca_down.shape()[0].value()
        )
        var nv = Int(in_proj_a.shape()[0].value())
        var kd = Int(recurrent_pool.shape()[2].value())
        var vd = Int(recurrent_pool.shape()[3].value())
        # An MXFP8 grid's leading dim is a tile count, so the widths come from
        # the fp16 operands (`conv_weight`, `in_proj_a`, the pool) then.
        var conv_dim = Int(conv_weight.shape()[0].value()) if dense_mx else Int(
            in_proj_qkv.shape()[0].value()
        )
        var value_dim = nv * vd if dense_mx else Int(
            in_proj_z.shape()[0].value()
        )
        var nk = (conv_dim - value_dim) // 2 // max(kd, 1)
        var E = Int(gate_weight.shape()[0].value())
        # The packed MXFP6 grid's leading dim is a tile count
        # (`ceildiv(shared_dim, 32)`), not `shared_dim` itself -- `moe_impl=1`
        # must pass the real width as `shared_dim_param` (mirroring...
        var shared_dim = shared_dim_param if (
            moe_impl == 1 or shared_mx8
        ) else Int(shared_gate_proj.shape()[0].value())
        var batch = Int(conv_row_id.shape()[0].value())
        _check_gdn_layer[name, top_k](
            tokens, batch, hidden, hc, lowrank, nv, nk, kd, vd, num_ranks
        )
        if (
            Int(hs.shape()[1].value()) != hc * hidden
            or Int(out_hs.shape()[0].value()) != tokens
            or Int(out_hs.shape()[1].value()) != hc * hidden
        ):
            raise Error(name, ": out_hs must match hs [T, hc * hidden]")
        if (
            value_dim != nv * vd
            or conv_dim != 2 * nk * kd + value_dim
            or Int(in_proj_b.shape()[0].value()) != nv
            or Int(in_proj_a.shape()[1].value()) != hidden
            or Int(in_proj_b.shape()[1].value()) != hidden
        ):
            raise Error(name, ": the mixer's projections do not fit")
        comptime if dense_mx:
            check_mx8_grid(
                name,
                "in_proj_qkv",
                Int(in_proj_qkv.shape()[0].value()),
                Int(in_proj_qkv.shape()[1].value()),
                conv_dim,
                hidden,
            )
            check_mx8_grid(
                name,
                "in_proj_z",
                Int(in_proj_z.shape()[0].value()),
                Int(in_proj_z.shape()[1].value()),
                value_dim,
                hidden,
            )
            check_mx8_grid(
                name,
                "out_proj",
                Int(out_proj.shape()[0].value()),
                Int(out_proj.shape()[1].value()),
                hidden,
                value_dim,
            )
        else:
            if (
                Int(in_proj_qkv.shape()[1].value()) != hidden
                or Int(in_proj_z.shape()[1].value()) != hidden
                or Int(out_proj.shape()[0].value()) != hidden
                or Int(out_proj.shape()[1].value()) != value_dim
            ):
                raise Error(name, ": the mixer's projections do not fit")
        if (
            Int(conv_weight.shape()[0].value()) != conv_dim
            or Int(conv_weight.shape()[1].value()) != 4
            or Int(conv_pool.shape()[1].value()) != conv_pool_channels(conv_dim)
            or Int(conv_pool.shape()[2].value()) != 3
            or Int(recurrent_pool.shape()[1].value()) != nv
            or Int(dt_bias.shape()[0].value()) != nv
            or Int(a_log.shape()[0].value()) != nv
            or Int(norm_weight.shape()[0].value()) != vd
            or Int(recurrent_row_id.shape()[0].value()) != batch
            or Int(input_row_offsets.shape()[0].value()) != batch + 1
        ):
            raise Error(name, ": conv, state or row-id operands do not fit")
        if (
            Int(hca_norm.shape()[0].value()) != hc * hidden
            or Int(hca_inject.shape()[1].value()) != hc * hidden
            or Int(hcb_norm.shape()[0].value()) != hc * hidden
            or Int(hcb_inject.shape()[0].value()) != hc
            or Int(hcb_inject.shape()[1].value()) != hc * hidden
        ):
            raise Error(name, ": a hyper-connection site's operands are off")
        comptime if dense_mx:
            check_mx8_grid(
                name,
                "hca_down",
                Int(hca_down.shape()[0].value()),
                Int(hca_down.shape()[1].value()),
                lowrank,
                hc * hidden,
            )
            check_mx8_grid(
                name,
                "hca_up",
                Int(hca_up.shape()[0].value()),
                Int(hca_up.shape()[1].value()),
                hc * hidden,
                lowrank,
            )
            check_mx8_grid(
                name,
                "hcb_down",
                Int(hcb_down.shape()[0].value()),
                Int(hcb_down.shape()[1].value()),
                lowrank,
                hc * hidden,
            )
            check_mx8_grid(
                name,
                "hcb_up",
                Int(hcb_up.shape()[0].value()),
                Int(hcb_up.shape()[1].value()),
                hc * hidden,
                lowrank,
            )
            # `next_hca_down` is not read with MXFP8 site weights.
        else:
            if (
                Int(hca_down.shape()[1].value()) != hc * hidden
                or Int(hca_up.shape()[0].value()) != hc * hidden
                or Int(hca_up.shape()[1].value()) != lowrank
                or Int(hcb_down.shape()[0].value()) != lowrank
                or Int(hcb_down.shape()[1].value()) != hc * hidden
                or Int(hcb_up.shape()[0].value()) != hc * hidden
                or Int(hcb_up.shape()[1].value()) != lowrank
                or Int(next_hca_down.shape()[0].value()) != lowrank
                or Int(next_hca_down.shape()[1].value()) != hc * hidden
            ):
                raise Error(
                    name, ": a hyper-connection site's operands are off"
                )
        # The row cap and the collective's slot cap are the decode launch's;
        # prefill checks the same shapes at one row.
        var decode = tokens == batch and tokens <= QWEN4_EXP_MOE_MAX_ROWS
        check_moe_half[
            name,
            top_k,
            moe_impl == 1,
            shared_prefetched=moe_impl == 0 and not shared_mx8,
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
            Int(gate_weight.shape()[1].value()),
            (
                Int(shared_gate_proj.shape()[0].value()),
                Int(shared_gate_proj.shape()[1].value()),
            ),
            (
                Int(shared_up_proj.shape()[0].value()),
                Int(shared_up_proj.shape()[1].value()),
            ),
            (
                Int(shared_down_proj.shape()[0].value()),
                Int(shared_down_proj.shape()[1].value()),
            ),
            (
                Int(shared_expert_gate.shape()[0].value()),
                Int(shared_expert_gate.shape()[1].value()),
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
            if Int(shared_gate_up_proj.shape()[0].value()) != 2 * Int(
                shared_gate_proj.shape()[0].value()
            ) or Int(shared_gate_up_proj.shape()[1].value()) != Int(
                shared_gate_proj.shape()[1].value()
            ):
                raise Error(
                    name,
                    (
                        ": shared_gate_up_proj must be shared_gate_proj and"
                        " shared_up_proj concatenated (2x the tile rows, same"
                        " columns)"
                    ),
                )
        var pool_window = GdnPoolWindow.whole()
        comptime if map_slice != 0:
            if (
                Int(conv_row_host.shape()[0].value()) != batch
                or Int(rec_row_host.shape()[0].value()) != batch
            ):
                raise Error(name, ": map_slice needs [batch] host row ids")
            var conv_w = row_window(
                name,
                _p(conv_row_host).unsafe_bitcast[UInt32](),
                batch,
                Int(conv_pool.shape()[0].value()),
            )
            var rec_w = row_window(
                name,
                _p(rec_row_host).unsafe_bitcast[UInt32](),
                batch,
                Int(recurrent_pool.shape()[0].value()),
            )
            var conv_row = (
                Int(conv_pool.shape()[1].value())
                * Int(conv_pool.shape()[2].value())
                * 4
            )
            var rec_row = nv * kd * vd * 4
            var conv_s = window_slot(
                ctx,
                _pm(conv_pool),
                conv_w[0] * conv_row,
                (conv_w[0] + conv_w[1]) * conv_row,
                Int(conv_pool.shape()[0].value()) * conv_row,
            )
            var rec_s = window_slot(
                ctx,
                _pm(recurrent_pool),
                rec_w[0] * rec_row,
                (rec_w[0] + rec_w[1]) * rec_row,
                Int(recurrent_pool.shape()[0].value()) * rec_row,
            )
            if not pools_fit_whole(ctx, _pm(conv_pool), _pm(recurrent_pool)):
                pool_window = GdnPoolWindow(
                    conv_s[0], conv_s[1], rec_s[0], rec_s[1]
                )
        _gdn_layer_launch[
            top_k,
            hc_eps,
            norm_eps,
            ar_stage,
            moe_impl=moe_impl,
            map_slice=map_slice,
            w_e=w_e,
            lwf=w_fmt & (WF_DENSE_MX8 | WF_SHARED_MX8),
            sp_last=sp_last != 0,
            sp_hc=sp_hc != 0,
            state_deferred=kv_deferred != 0,
        ](
            ctx,
            StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR](
                _po(out_hs),
                _p(hs),
                _p(hs),
                _p(hca_norm),
                _p(hca_down),
                _p(hca_up),
                _p(hca_inject),
                _p(in_proj_qkv),
                _p(in_proj_z),
                _p(in_proj_a),
                _p(in_proj_b),
                _p(conv_weight),
                _p(dt_bias),
                _p(a_log),
                _p(norm_weight),
                _pm(conv_pool),
                _p(conv_row_id),
                _pm(recurrent_pool),
                _p(recurrent_row_id),
                _p(input_row_offsets),
                _p(out_proj),
                _p(hcb_norm),
                _p(hcb_down),
                _p(hcb_up),
                _p(hcb_inject),
                _p(gate_weight),
                _p(shared_gate_proj),
                _p(shared_up_proj),
                _p(shared_down_proj),
                _p(shared_expert_gate),
                _p(experts_gate_up),
                _p(experts_down),
                _p(shared_gate_up_proj),
                _p(next_hca_down),
            ),
            hidden,
            hc,
            lowrank,
            nv,
            nk,
            E,
            moe_dim,
            shared_dim,
            rank_id,
            num_ranks,
            tokens,
            batch,
            hca_flags,
            pool_window,
            deferred_units(
                Int(conv_pool.shape()[0].value())
                * Int(conv_pool.shape()[1].value())
                * Int(conv_pool.shape()[2].value())
            ),
            deferred_units(
                Int(recurrent_pool.shape()[0].value()) * nv * kd * vd
            ),
        )
