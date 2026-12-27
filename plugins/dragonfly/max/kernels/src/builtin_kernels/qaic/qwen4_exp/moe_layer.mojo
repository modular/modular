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
"""`moe.qwen4_exp_moe_layer`: one device's share of a qwen4_exp MoE block,
allreduce included, in one launch, for decode.

Target: Dragonfly. Cores and HVX threads come from the target; no phase
uses HMX.

`layers/moe.py` builds the block from separate ops: the router logits
(`x @ gate.weight^T`, fp16), `top_k`, the softmax of the top-k logits
(`Qwen4ExpMoEGate`), `moe.create.indices`, the expert-order gather, the
routed experts' `moe.ffn.mega.combine.mxfp6` (its GEMV arm at decode), the
shared expert (`gate_proj`, `up_proj`, silu product, `down_proj`, times
`sigmoid(x @ shared_expert_gate^T)`), the add, and the decoder's allreduce.
This op runs the same steps as phases of one kernel, a barrier over every
core between two phases where a later one reads what an earlier one wrote:

1. GEMVs on `x`: the router logits, the shared expert's gate and up rows and
   its gate scalar (`gemma4_moe_route._route_phase_gemv`, the fp16 GEMV's
   own multiply-accumulate).
2. Route. Every core routes every row from the logits (`_topk_row_keyed`,
   then the softmax of the top-k logits in fp32), counting-sorts the slots
   (`gemma4_moe_route._counting_sort`); core 0 publishes the tables and every
   core gathers its share of the expert-order rows.
3. Routed gate|up (`grouped_gemv_mxfp6_kernel`) and 4. down with the
   weighted combine (`ffn_gemv_arm._gemv_arm_down_combine`): the separate
   path's GEMV arm, unchanged.
5. Shared down: `silu(gate) * up` per row, its down GEMV, scaled by the
   sigmoid gate and added to the routed sum.
6. The allreduce, in place on the output (core 0's HVX threads exchange with
   the peers, every core finishes a slice: `hc_site.qwen4_exp_allreduce_phase`).

The launch takes two or more ranks (a power of two). Its collective shares
each rank's sequence counter with the stand-alone qshmem allreduce, so on
every rank the two must run in the same order; in the decoder the mixer's
allreduce always comes first.

`moe_impl=1` with the fp16 router takes up to `QWEN4_EXP_MOE_MAX_ROWS` rows in
one pass, so each weight streams once per launch. `moe_impl=0` keeps a pass's
rows times `top_k` within the GEMV arm's slot cap (`FFN_GEMV_ARM_MAX_ROWS`)
and runs more rows as passes over the same DDR arena.

The router and the shared expert also run as MXFP6 (or MXFP8) GEMVs, as
phase 1 selects by `router_mxfp6`, `shared_mxfp6` and `shared_mx8`.
"""

import extensibility
from extensibility import (
    Input,
    Output,
    Tensor,
    TileTensorable,
)

from std.math import align_up, ceildiv, exp, iota
from std.sys import size_of
from std.sys.defines import get_defined_bool
from std.utils import StaticTuple

from max.gpu.host import DeviceContext
from qaic_max.sync import _syncht, sync_hvx_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ..ffn_mega_moe.ffn_activation import ffn_silu, get_ffn_activation
from ..ffn_mega_moe.ffn_gemv_arm import (
    FFN_GEMV_ARM_MAX_ROWS,
    _gemv_arm_down_combine,
    ffn_gemv_arm_applies,
)
from ..ffn_mega_moe.ffn_layer_gemv import (
    FFN_W_MXFP4,
    FFN_W_MXFP6,
    FFN_W_MXFP8,
    _w_chunk_bytes,
    _layer_phase1,
    _layer_phase2_experts,
    _phase1_vtcm_bytes,
    _phase2_experts_vtcm_bytes,
)
from ..gemma4_moe_route import (
    _counting_sort,
    _counting_sort_distinct,
    _route_gemv_rows,
    _route_phase_gemv,
)
from ..gemv_mxfp6 import _ACC_BYTES, _CHUNK_K, _TILE_ROWS
from ..gemv_mxfp8 import gemv_mxfp8_batched_tiles
from ..glm53.common import DMA_THREAD, NUM_COMPUTE_THREADS, split_range
from .._device import DRAGONFLY
from ..glm53.layer_common import (
    F16Ptr,
    I32Ptr,
    U8Ptr,
    U32Ptr,
    Scratch,
    core_barrier,
    enqueue_layer,
    layer_ptr,
    region,
)
from ..grouped_matmul_ragged.grouped_gemv_mxfp4 import (
    grouped_gemv_mxfp4_kernel,
    grouped_gemv_mxfp4_vtcm_bytes,
)
from ..grouped_matmul_ragged.grouped_gemv_mxfp6 import (
    _MAX_TILES_PER_WORKER,
    grouped_gemv_mxfp6_kernel,
    grouped_gemv_mxfp6_vtcm_bytes,
)
from ..mxfp6 import MXFP6_NUM_BYTES_PER_CHUNK
from ..qshmem_allreduce import QSHMEM_ALLREDUCE_MAX_ELEMS, _ar_require_pow2
from qaic_max.qshim import (
    hexagon_dm_wait,
    qshim_get_base_vtcm_addr,
    qshim_get_vtcm_size,
)
from .launch_slice import QWEN4_EXP_PACK_LAYERS
from .decode_dispatch import (
    ARM_HMX,
    STAGE_ROUTER,
    decode_hmx_router,
    dense_arm,
)
from .vtcm_map import (
    TABLES_MAX_SLOTS,
    TABLES_SLOT,
    TABLES_SLOT_BYTES,
    resident_slot,
    assert_below_resident,
    NORMED_SLOT,
    NORMED_SLOT_BYTES,
    RESIDENT_BASE,
    ROUTER_SLOT,
    ROUTER_SLOT_BYTES,
)
from ..softmax.reduce import reduce_add
from ..utils import (
    DRAGONFLY_NUM_CORES,
    fmac_sf_hf,
    global_barrier,
    monotone_key,
)
from qaic_max.dma import DMAOps
from .hc_site import (
    _HCS_NHANDLES,
    _HCS_O_END,
    LOOP_MXFP8_WIN_CHUNKS,
    MX8_CHUNK_BYTES,
    _gemv_mxfp6_rows,
    _gemv_mxfp8_rows,
    check_mx8_grid,
    mx8_grid_bytes,
    qwen4_exp_allreduce_begin,
    qwen4_exp_allreduce_phase,
)
from ..glm53.layer_trace import (
    GLM53_TRACE_BYTES,
    DRAGONFLY_LAYER_STAMP,
    DRAGONFLY_STAMP_VTCM_RESERVE,
    ST_QE_AR,
    ST_QE_BAR_DOWN,
    ST_QE_BAR_GEMV,
    ST_QE_BAR_GUP,
    ST_QE_BAR_ROUTE,
    ST_QE_DOWN,
    ST_QE_GEMV,
    ST_QE_GUP,
    ST_QE_SHARED,
    ST_QE_SLOTMAP,
    ST_QE_SORT,
    ST_QE_TABLES,
    ST_QE_TOPK,
    glm53_stamp,
    glm53_stamp_close,
    glm53_stamp_open,
)

comptime _LAYER_CORES: Int = DRAGONFLY_NUM_CORES
comptime _VEC_W: Int = 64
"""fp16 lanes per HVX vector."""
comptime _COL_GROUP: Int = 32
"""Output columns a shared-down worker takes at a time: 64 bytes, so every
transfer of an output slice starts on a 64-byte boundary."""
comptime _NPTR: Int = 12
"""Pointer arguments of `qwen4_exp_moe_layer_kernel`, in signature order."""
comptime _NINT: Int = 6
comptime _QE_SUM_LANES: Int = HVX_VECTOR_SIZE // 4
"""`moe_impl=1`'s combine phase's fp32 accumulator width -- GLM's
`_combine_phase`'s `_SUM_LANES`, ported without its `+shared` term."""


comptime qwen4_exp_moe_max_rows[top_k: Int]: Int = (
    FFN_GEMV_ARM_MAX_ROWS // top_k
)
"""The GEMV arm's routed-slot cap over `top_k`: the layer kernels' mixer row
group, and `moe_impl=0`'s pass. Decode gates on `QWEN4_EXP_MOE_MAX_ROWS`."""
comptime QWEN4_EXP_MOE_MAX_ROWS: Int = 24
"""The most rows one decode launch takes; `moe_impl=1` with the fp16 router
runs them as one MoE pass. Phase 1 stages every token and routed row in each
core's VTCM (`check_moe_half`): about 56 KB a row at top-k 10, hidden 2560."""


@always_inline
def _vtcm(nbytes: Int) -> Int:
    return align_up(nbytes, HVX_VECTOR_SIZE)


@always_inline
def qwen4_exp_write_row_ids(dst: U32Ptr, rows: Int):
    """Core 0, thread 0 stores `0..rows` to `dst`: a row group's identity
    `row_offsets`, closed at `[batch]` as the scorers read it. Waits."""
    if Int(npu_core_idx()) == 0 and Int(npu_thread_idx()) == 0:
        var vtcm = VTCMAllocator()
        var ids = vtcm.alloc(_vtcm((rows + 1) * 4)).unsafe_bitcast[UInt32]()
        for i in range(rows + 1):
            ids.unsafe_offset(i)[] = UInt32(i)
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(0),
                ids.unsafe_bitcast[UInt8](),
                (rows + 1) * 4,
                dst.unsafe_bitcast[UInt8](),
                0,
            )
        )


struct MoeLayerScratch:
    """Byte offsets of the DDR arena's regions, for at least
    `QWEN4_EXP_MOE_MAX_ROWS` rows whatever `rows` a caller passes, so the
    host's and every kernel's layout agree with a one-pass launch."""

    var total: Int
    var scores: Int
    var sh_gate: Int
    var sh_up: Int
    var sh_scale: Int
    var router_weight: Int
    var expert_start: Int
    var expert_ids: Int
    var restore: Int
    var token_order: Int
    var expert_in: Int
    var gate_up: Int
    var routed: Int
    var sh_act: Int
    var sh_down: Int
    var qe_gu_s: Int
    var qe_partials: Int

    def __init__(
        out self,
        rows_in: Int,
        top_k: Int,
        hidden: Int,
        E: Int,
        moe_dim: Int,
        shared_dim: Int,
        shared_mxfp6: Bool = False,
        moe_impl1: Bool = False,
        wide: Bool = False,
    ):
        var rows = max(rows_in, QWEN4_EXP_MOE_MAX_ROWS)
        var total = rows * top_k
        var s = Scratch()
        # MXFP6 shared GEMVs write whole padded tile rows.
        var shared_stride = align_up(
            shared_dim, _TILE_ROWS
        ) if shared_mxfp6 else shared_dim
        # `wide` holds every row's scores for the one HMX router GEMM, plus
        # its 32 padded store rows.
        self.scores = s.take((rows + 32 if wide else rows) * E, 2)
        self.sh_gate = s.take(rows * shared_stride, 2)
        self.sh_up = s.take(rows * shared_stride, 2)
        self.sh_scale = s.take(rows, 2)
        self.router_weight = s.take(total, 2)
        self.expert_start = s.take(E + 1, 4)
        self.expert_ids = s.take(E, 4)
        self.restore = s.take(total, 4)
        self.token_order = s.take(total, 4)
        self.expert_in = s.take(total * hidden, 2)
        self.gate_up = s.take(total * 2 * align_up(moe_dim, _TILE_ROWS), 2)
        self.routed = s.take(rows * hidden, 2)
        # The MXFP6 shared expert's product and down output; nothing for fp16.
        self.sh_act = s.take(rows * shared_dim if shared_mxfp6 else 0, 2)
        self.sh_down = s.take(rows * hidden if shared_mxfp6 else 0, 2)
        # `moe_impl=1` only: `_layer_phase1`'s shared gate|up tiles (`[rows,
        # 2*align_up(shared_dim,32)]`) and `_layer_phase2_experts`'s unweighted
        # expert-order down partials (`[total, hidden]`, combined by...
        var n_shared = 2 * align_up(shared_dim, _TILE_ROWS)
        self.qe_gu_s = s.take(rows * n_shared if moe_impl1 else 0, 2)
        self.qe_partials = s.take(total * hidden if moe_impl1 else 0, 2)
        self.total = s.bytes


@inline(.never)
def _gemv_phase[
    num_cores: Int
](
    scores: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_scale: F16Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    w_gate: F16Ptr,
    w_up: F16Ptr,
    w_scale: F16Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
    shared_dim: Int,
):
    """Phase 1: the four fp16 GEMVs on `x`, one after another on every core;
    a core barrier between two, since each restages `x` in the VTCM the
    previous one's threads may still be reading."""
    _route_phase_gemv[num_cores](scores, x, router_w, rows, hidden, E)
    core_barrier()
    _route_phase_gemv[num_cores](sh_gate, x, w_gate, rows, hidden, shared_dim)
    core_barrier()
    _route_phase_gemv[num_cores](sh_up, x, w_up, rows, hidden, shared_dim)
    core_barrier()
    _route_phase_gemv[num_cores](sh_scale, x, w_scale, rows, hidden, 1)
    _syncht()


comptime _SHARED_PREFETCH_BYTES: Int = 1024 * 1024
"""VTCM bytes reserved for one resident shared-expert weight copy (gate or
up); both copies are a quarter of the smallest VTCM. `check_moe_half` raises
if `shared_dim * hidden * 2` exceeds it (819 KB at TP4)."""


@always_inline
def _shared_prefetch_vtcm_base() -> U8Ptr:
    """The fixed VTCM region the mixer allreduce's idle cores stream the shared
    expert's gate and up weights into (`prefetch_shared_gate_up_begin`), gate
    at this address and up `_SHARED_PREFETCH_BYTES` past it."""
    return qshim_get_base_vtcm_addr().unsafe_offset(
        Int(qshim_get_vtcm_size())
        - DRAGONFLY_STAMP_VTCM_RESERVE
        - 2 * _SHARED_PREFETCH_BYTES
    )


# AI200 check: one transfer per unit was tuned on AI100 only (24 rows); AI200
# keeps the previous 2, whose DMA wants large transfers too.
comptime QE_P2_SPAN_WINDOWS: Int = 1 if DRAGONFLY_NUM_CORES >= 16 else 2
"""`moe_impl=1`'s phase 2 transfers per unit (`_layer_phase2_experts`'s
`span_windows`): a submit costs the issuing thread more than the overlap of
decode with the rest of the span saves."""
# AI200 check: the early span transfer was measured on AI100 only.
comptime QE_EARLY_SPANS: Bool = get_defined_bool[
    "QWEN4_EXP_EARLY_SPANS", True
]()
"""`-D QWEN4_EXP_EARLY_SPANS=False`: phase 2 without `early_spans` (bisect)."""
# AI200 check: a ring above 1x faulted the AI200 decode launch; re-measure
# there before raising it.
comptime QE_P1_WIN_SCALE: Int = 2 if DRAGONFLY_NUM_CORES >= 16 else 1
"""`moe_impl=1`'s phase 1 weight window, in multiples of the default window's
bytes (`_layer_phase1`'s `win_scale`). 2 on AI100: a 2560-wide MXFP8 tile is
still one transfer, and the ring leaves VTCM for a 24-row pass. 1 on AI200."""
comptime _QE_TABLES_MAX_EXPERTS: Int = 2048
"""The most experts `TABLES_SLOT` holds tables for (512 for this model);
`check_moe_half` raises above it."""
comptime _QE_TABLES_W_OFF: Int = 0
comptime _QE_TABLES_RESTORE_OFF: Int = align_up(
    TABLES_MAX_SLOTS * 2, HVX_VECTOR_SIZE
)
comptime _QE_TABLES_ESI_OFF: Int = _QE_TABLES_RESTORE_OFF + align_up(
    TABLES_MAX_SLOTS * 4, HVX_VECTOR_SIZE
)
comptime _QE_TABLES_SLOT_BYTES: Int = _QE_TABLES_ESI_OFF + 2 * align_up(
    (_QE_TABLES_MAX_EXPERTS + 1) * 4, HVX_VECTOR_SIZE
)
"""`TABLES_SLOT`'s size: the router weights and the restore map at the slot
cap, then `expert_start_indices` and `expert_ids` at the expert cap, each
`(E + 1)` words as `_route_phase` allocates them. About 20 KiB."""


@always_inline
def _qe_tables_slot() -> U8Ptr:
    """`TABLES_SLOT`: where `moe_impl=1`'s `_route_phase` leaves the routing
    tables in each core's own VTCM for the phases after it, directly below
    `_shared_prefetch_vtcm_base()`'s region."""
    comptime assert (
        _QE_TABLES_SLOT_BYTES <= TABLES_SLOT_BYTES
    ), "the MoE routing tables outgrew vtcm_map.TABLES_SLOT"
    return resident_slot[UInt8, TABLES_SLOT]().unsafe_origin_cast[
        MutUnsafeAnyOrigin
    ]()


@always_inline
def _qe_tables_weight() -> F16Ptr:
    return (
        _qe_tables_slot()
        .unsafe_offset(_QE_TABLES_W_OFF)
        .unsafe_bitcast[Float16]()
    )


@always_inline
def _qe_tables_restore() -> U32Ptr:
    return (
        _qe_tables_slot()
        .unsafe_offset(_QE_TABLES_RESTORE_OFF)
        .unsafe_bitcast[UInt32]()
    )


@always_inline
def _qe_tables_esi() -> U32Ptr:
    return (
        _qe_tables_slot()
        .unsafe_offset(_QE_TABLES_ESI_OFF)
        .unsafe_bitcast[UInt32]()
    )


@always_inline
def _qe_tables_eid(E: Int) -> I32Ptr:
    return (
        _qe_tables_slot()
        .unsafe_offset(_QE_TABLES_ESI_OFF + _vtcm((E + 1) * 4))
        .unsafe_bitcast[Int32]()
    )


@always_inline
def _shared_prefetch_nsp_span(
    num_cores: Int, shared_dim: Int
) -> Tuple[Int, Int]:
    """This core's row range of the shared expert's `[shared_dim, hidden]`
    weights, the same `nsp_start`/`nsp_end` split `_route_phase_gemv`'s
    `rows_per_nsp = ceildiv(E, effective_num_cores)` computes."""
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var rows_per_nsp = ceildiv(shared_dim, effective_num_cores)
    var nsp_start = Int(npu_core_idx()) * rows_per_nsp
    var nsp_end = min(nsp_start + rows_per_nsp, shared_dim)
    return (nsp_start, nsp_end)


@inline(.never)
def prefetch_shared_gate_up_begin[
    num_cores: Int
](w_sh_gate: U8Ptr, w_sh_up: U8Ptr, shared_dim: Int, hidden: Int) -> Array[
    UInt32, 2
]:
    """Starts a DMA, on every core, of that core's own row slice of the shared
    expert's gate and up weights into its own local VTCM."""
    var handles = Array[UInt32, 2](fill=0)
    if Int(npu_thread_idx()) == Int(DMA_THREAD):
        var span = _shared_prefetch_nsp_span(num_cores, shared_dim)
        var nsp_start = span[0]
        var n_count = span[1] - nsp_start
        if n_count > 0:
            var row_bytes = hidden * 2
            var byte_off = nsp_start * row_bytes
            var nbytes = UInt32(n_count * row_bytes)
            var base = _shared_prefetch_vtcm_base()
            handles[0] = DMAOps.submit_linear(
                DMA_THREAD,
                w_sh_gate.unsafe_offset(byte_off),
                nbytes,
                base.unsafe_offset(byte_off),
                True,
                0,
            )
            handles[1] = DMAOps.submit_linear(
                DMA_THREAD,
                w_sh_up.unsafe_offset(byte_off),
                nbytes,
                base.unsafe_offset(_SHARED_PREFETCH_BYTES + byte_off),
                True,
                0,
            )
    return handles^


@inline(.never)
def prefetch_shared_gate_up_wait[
    num_cores: Int
](handles: Array[UInt32, 2], shared_dim: Int):
    """Waits for `prefetch_shared_gate_up_begin`'s DMAs, on the same DMA
    thread of every core that issued them (a core whose slice is empty,
    `n_count == 0`, issued nothing and must not wait)."""
    if Int(npu_thread_idx()) == Int(DMA_THREAD):
        var span = _shared_prefetch_nsp_span(num_cores, shared_dim)
        if span[1] > span[0]:
            _ = DMAOps.wait(handles[0])
            _ = DMAOps.wait(handles[1])


@always_inline
def _router_slice_rows[num_cores: Int](E: Int) -> Tuple[Int, Int]:
    """This core's router rows `[lo, hi)`: the `ceildiv(E, cores)` split
    `_route_phase_gemv` deals, so a prefetch covers exactly the rows its own
    `_route_phase_gemv_vtcm_w` threads read."""
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var rows_per_nsp = ceildiv(E, effective_num_cores)
    var lo = min(Int(npu_core_idx()) * rows_per_nsp, E)
    return (lo, min(lo + rows_per_nsp, E))


@always_inline
def moe_router_prefetch_fits[num_cores: Int](E: Int, hidden: Int) -> Bool:
    """Whether a core's router slice fits `ROUTER_SLOT`
    (`ceildiv(E, cores) * hidden * 2` bytes; 160 KiB at E=512, hidden=2560,
    16 cores)."""
    var effective_num_cores = min(Int(num_cores), DRAGONFLY_NUM_CORES)
    return ceildiv(E, effective_num_cores) * hidden * 2 <= ROUTER_SLOT_BYTES


@inline(.never)
def moe_router_prefetch_begin[
    num_cores: Int
](router_w: F16Ptr, E: Int, hidden: Int) -> UInt32:
    """The router prefetch hook (M3)."""
    if Int(npu_thread_idx()) != Int(DMA_THREAD):
        return 0
    var span = _router_slice_rows[num_cores](E)
    if span[1] <= span[0]:
        return 0
    debug_assert(
        moe_router_prefetch_fits[num_cores](E, hidden),
        "qwen4_exp moe: the router slice does not fit ROUTER_SLOT",
    )
    # One descriptor moves at most 65,535 B: copy in chunks.
    return DMAOps.submit_linear_copy(
        DMA_THREAD,
        router_w.unsafe_bitcast[UInt8]().unsafe_offset(span[0] * hidden * 2),
        (span[1] - span[0]) * hidden * 2,
        resident_slot[UInt8, ROUTER_SLOT]().unsafe_origin_cast[
            MutUnsafeAnyOrigin
        ](),
        0,
    )


@inline(.never)
def moe_router_prefetch_wait[num_cores: Int](handle: UInt32, E: Int):
    """Waits for `moe_router_prefetch_begin`'s DMA on the thread that issued
    it; every other thread returns at once. The caller orders `ROUTER_SLOT`
    before its readers with a barrier."""
    if Int(npu_thread_idx()) != Int(DMA_THREAD):
        return
    var span = _router_slice_rows[num_cores](E)
    if span[1] > span[0]:
        _ = DMAOps.wait(handle)


comptime _SHARED_GU_SLOTS_MAX: Int = 8
"""Gate|up slots one core's resident layout holds (a DMA handle each)."""
comptime _SHARED_HANDLE_WORDS: Int = NUM_COMPUTE_THREADS + _SHARED_GU_SLOTS_MAX
comptime SharedHandles = Array[UInt32, 1]
"""A vestigial token, kept for the call sites: the wait never reads it. The
handles live in VTCM (`_shared_handles`), so one prefetch may be in flight."""


@always_inline
def _shared_handles() -> Pointer[UInt32, MutUnsafeAnyOrigin]:
    """The DMA thread's handle store: the tail of `NORMED_SLOT`, idle in the
    allreduce gap the prefetch spans. The HC stream's handles (`_hcs_handles`)
    start lower in the same slot and must end below these."""
    comptime assert (
        align_up(_HCS_O_END, HVX_VECTOR_SIZE) + 4 * _HCS_NHANDLES
        <= NORMED_SLOT_BYTES - 4 * _SHARED_HANDLE_WORDS
    ), "the HC stream handles reach the MoE shared-prefetch handles"
    return (
        resident_slot[UInt32, NORMED_SLOT]()
        .unsafe_offset(NORMED_SLOT_BYTES // 4 - _SHARED_HANDLE_WORDS)
        .unsafe_origin_cast[MutUnsafeAnyOrigin]()
    )


@always_inline
def _shared_resident_geometry[
    w_s: Int, num_cores: Int
](hidden: Int, shared_dim: Int) -> Tuple[Int, Int, Int, Int, Int, Int]:
    """The shared expert's resident layout (`moe_shared_prefetch_begin`):
    `(gate|up tile bytes, that padded, down run bytes per thread (padded),
    down tiles per thread, shared gate|up tiles, gate|up slots per core)`.
    Tile `u` sits in slot `u // cores`; the down runs follow the slots."""
    var cb = _w_chunk_bytes[w_s]
    var gu_tile = ceildiv(hidden, _CHUNK_K) * cb
    var s_tile = ceildiv(shared_dim, _CHUNK_K) * cb
    var workers = min(Int(num_cores), DRAGONFLY_NUM_CORES) * NUM_COMPUTE_THREADS
    var sh_per = ceildiv(ceildiv(hidden, _TILE_ROWS), workers)
    return (
        gu_tile,
        align_up(gu_tile, HVX_VECTOR_SIZE),
        align_up(sh_per * s_tile, HVX_VECTOR_SIZE),
        sh_per,
        2 * ceildiv(shared_dim, _TILE_ROWS),
        ceildiv(
            2 * ceildiv(shared_dim, _TILE_ROWS),
            min(Int(num_cores), DRAGONFLY_NUM_CORES),
        ),
    )


@always_inline
def moe_shared_prefetch_fits[
    w_s: Int, num_cores: Int
](hidden: Int, shared_dim: Int) -> Bool:
    """Whether the shared expert fits VTCM for `moe_impl=1`: gate|up tile `u`
    on core `u % cores`, slot `u // cores`, plus the down runs."""
    var g = _shared_resident_geometry[w_s, num_cores](hidden, shared_dim)
    return (
        g[5] <= _SHARED_GU_SLOTS_MAX
        and g[5] * g[1] + NUM_COMPUTE_THREADS * g[2]
        <= 2 * _SHARED_PREFETCH_BYTES
    )


@always_inline
def _shared_resident_off() -> Int:
    """The resident shared region's byte offset from this core's VTCM base."""
    return Int(_shared_prefetch_vtcm_base()) - Int(qshim_get_base_vtcm_addr())


@always_inline
def _shared_gu_tile(core: Int, cores: Int, slot: Int) -> Int:
    """The shared gate|up tile in `core`'s `slot`: tile `u` sits on core
    `u % cores`, slot `u // cores`."""
    return core + cores * slot


@inline(.never)
def moe_shared_prefetch_begin[
    w_s: Int, num_cores: Int
](w_sgu: U8Ptr, w_sdn: U8Ptr, hidden: Int, shared_dim: Int) -> SharedHandles:
    """The shared-expert prefetch hook (M4): handle `t` is thread `t`'s down
    run, `NUM_COMPUTE_THREADS + j` gate|up slot `j` (`SharedHandles`)."""
    var handles = SharedHandles(fill=0)
    if Int(npu_thread_idx()) != Int(DMA_THREAD):
        return handles^
    var hh = _shared_handles()
    comptime cb = _w_chunk_bytes[w_s]
    var g = _shared_resident_geometry[w_s, num_cores](hidden, shared_dim)
    var base = _shared_prefetch_vtcm_base()
    var core = Int(npu_core_idx())
    var cores = min(Int(num_cores), DRAGONFLY_NUM_CORES)
    debug_assert(
        cores == min(Int(num_cores), Int(npu_num_cores())),
        "the shared-expert slot deal must see the same core count as phase 1",
    )
    for j in range(g[5]):
        var u = _shared_gu_tile(core, cores, j)
        if u < g[4]:
            hh.unsafe_store(
                NUM_COMPUTE_THREADS + j,
                DMAOps.submit_linear_copy(
                    DMA_THREAD,
                    w_sgu.unsafe_offset(u * g[0]),
                    g[0],
                    base.unsafe_offset(j * g[1]),
                    0,
                ),
            )
    var s_tile = ceildiv(shared_dim, _CHUNK_K) * cb
    var row_tiles = ceildiv(hidden, _TILE_ROWS)
    for t in range(NUM_COMPUTE_THREADS):
        var first = min((core + cores * t) * g[3], row_tiles)
        var count = min(g[3], row_tiles - first)
        if count > 0:
            hh.unsafe_store(
                t,
                DMAOps.submit_linear_copy(
                    DMA_THREAD,
                    w_sdn.unsafe_offset(first * s_tile),
                    count * s_tile,
                    base.unsafe_offset(g[5] * g[1] + t * g[2]),
                    0,
                ),
            )
    return handles^


@inline(.never)
def moe_shared_prefetch_wait[
    w_s: Int, num_cores: Int
](handles: SharedHandles, hidden: Int, shared_dim: Int):
    """Waits for `moe_shared_prefetch_begin`'s DMAs on the DMA thread that
    issued them; every other thread returns at once."""
    if Int(npu_thread_idx()) != Int(DMA_THREAD):
        return
    var hh = _shared_handles()
    var g = _shared_resident_geometry[w_s, num_cores](hidden, shared_dim)
    var core = Int(npu_core_idx())
    var cores = min(Int(num_cores), DRAGONFLY_NUM_CORES)
    for j in range(g[5]):
        if _shared_gu_tile(core, cores, j) < g[4]:
            _ = DMAOps.wait(hh.unsafe_load(NUM_COMPUTE_THREADS + j))
    var row_tiles = ceildiv(hidden, _TILE_ROWS)
    for t in range(NUM_COMPUTE_THREADS):
        var first = min((core + cores * t) * g[3], row_tiles)
        if min(g[3], row_tiles - first) > 0:
            _ = DMAOps.wait(hh.unsafe_load(t))


@inline(.never)
def _route_phase_gemv_vtcm_w[
    num_cores: Int
](
    scores: F16Ptr,
    router_in: F16Ptr,
    router_w_vtcm: F16Ptr,
    num_rows: Int,
    K: Int,
    E: Int,
):
    """`_route_phase_gemv` with the weight already resident in VTCM, one
    contiguous `[E, K]` copy every core reads: stages only the activation."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    debug_assert(
        K % _VEC_W == 0,
        "qwen4_exp moe prefetched gemv: K must be a vector multiple",
    )

    var vtcm = VTCMAllocator()
    var a_row_bytes = align_up(K * 2, HVX_VECTOR_SIZE)
    var a_vtcm = vtcm.alloc(num_rows * a_row_bytes)
    var rows_per_nsp = ceildiv(E, effective_num_cores)
    var rows_per_thread = ceildiv(rows_per_nsp, NUM_COMPUTE_THREADS)

    if thread_id == 0:
        var ha = DMAOps.submit_2d_unsafe(
            0,
            router_in.unsafe_bitcast[UInt8](),
            a_vtcm,
            UInt32(num_rows),
            UInt32(K * 2),
            UInt32(a_row_bytes),
            UInt32(K * 2),
            True,
            0,
        )
        _ = DMAOps.wait(ha)
    sync_hvx_threads(UInt32(thread_id))

    var nsp_start = nsp_id * rows_per_nsp
    var nsp_end = min(nsp_start + rows_per_nsp, E)
    var t_start = nsp_start + thread_id * rows_per_thread
    var t_end = min(t_start + rows_per_thread, nsp_end)
    var n_count = t_end - t_start
    if n_count <= 0:
        return
    _route_gemv_rows(
        scores,
        a_vtcm.unsafe_bitcast[Float16](),
        router_w_vtcm.unsafe_offset(t_start * K),
        num_rows,
        a_row_bytes // 2,
        K,
        E,
        t_start,
        n_count,
    )


@inline(.never)
def _gemv_phase_prefetched[
    num_cores: Int
](
    scores: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_scale: F16Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    w_scale: F16Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
    shared_dim: Int,
):
    """`_gemv_phase` with the shared expert's gate and up weights already
    resident in VTCM (`prefetch_shared_gate_up_begin`/`_wait`, run during the
    mixer allreduce): the router and scale GEMVs are unchanged, still DDR."""
    _route_phase_gemv[num_cores](scores, x, router_w, rows, hidden, E)
    core_barrier()
    var base = _shared_prefetch_vtcm_base()
    _route_phase_gemv_vtcm_w[num_cores](
        sh_gate, x, base.unsafe_bitcast[Float16](), rows, hidden, shared_dim
    )
    core_barrier()
    _route_phase_gemv_vtcm_w[num_cores](
        sh_up,
        x,
        base.unsafe_offset(_SHARED_PREFETCH_BYTES).unsafe_bitcast[Float16](),
        rows,
        hidden,
        shared_dim,
    )
    core_barrier()
    _route_phase_gemv[num_cores](sh_scale, x, w_scale, rows, hidden, 1)
    _syncht()


@always_inline
def _softmax_top_k[TOP_K: Int](weight: F16Ptr, vals: F16Ptr):
    """`weight = softmax(vals)` over the `TOP_K` selected logits, in fp32,
    rounded to fp16: `Qwen4ExpMoEGate`'s softmax of the top-k logits. `vals`
    is in descending order, so `vals[0]` is the row maximum."""
    var top = Float32(vals[])
    var e = StaticTuple[Float32, TOP_K]()
    var total = Float32(0)
    comptime for k in range(TOP_K):
        e[k] = exp(Float32(vals.unsafe_offset(k)[]) - top)
        total += e[k]
    comptime for k in range(TOP_K):
        weight.unsafe_offset(k)[] = (e[k] / total).cast[DType.float16]()


@always_inline
def _topk_row_keyed[
    k: Int
](row_in: F16Ptr, keys: U32Ptr, row_val: F16Ptr, row_idx: I32Ptr, n: Int):
    """`_topk_row`'s `k` picks (largest first, the lowest index among equal
    scores) from one fp16 row of `n` scores, in integer arithmetic: every score
    becomes a 32-bit key (order-preserving fp16 bits over the inverted index),
    so a pass is one vector max-reduce and no equality scan. `keys` holds
    `align_up(n, W)` words; `row_in` is not modified. Keys are
    `monotone_key`'s, as in `moe_topk_router`: -0.0 ranks as +0.0 and a NaN
    below every number."""
    comptime W = HVX_VECTOR_SIZE // size_of[UInt32]()
    var n_vec = (n // W) * W
    var n_pad = align_up(n, W)
    var lanes = iota[DType.uint32, W]()
    for i in range(0, n_vec, W):
        var key = monotone_key(row_in.unsafe_load[width=W](i))
        keys.unsafe_store[width=W](
            i,
            (key << 16) | (SIMD[DType.uint32, W](0xFFFF) - (lanes + UInt32(i))),
        )
    for i in range(n_vec, n_pad):
        var key: UInt32 = 0
        if i < n:
            key = (
                monotone_key[DType.float16, 1](row_in.unsafe_offset(i)[])[0]
                << 16
            )
            key |= 0xFFFF - UInt32(i)
        keys.unsafe_offset(i)[] = key
    for ki in range(k):
        var acc = SIMD[DType.uint32, W](0)
        for i in range(0, n_pad, W):
            acc = max(acc, keys.unsafe_load[width=W](i))
        var idx = Int(0xFFFF - (acc.reduce_max() & 0xFFFF))
        row_val.unsafe_offset(ki)[] = row_in.unsafe_offset(idx)[]
        row_idx.unsafe_offset(ki)[] = Int32(idx)
        keys.unsafe_offset(idx)[] = 0


@inline(.never)
def _counting_sort_threads(
    token_expert_order: U32Ptr,
    expert_start_indices: U32Ptr,
    restore_token_order: U32Ptr,
    expert_ids: I32Ptr,
    router_idx: I32Ptr,
    n: Int,
    num_experts: Int,
    tid: Int,
):
    """`_counting_sort`'s tables, bit for bit, on every HVX thread via vector
    compares (scalar VTCM loads are slow): a slot's place is the count of slots
    before it by (expert, slot). Thread `t` owns vectors `t`, `t + T`, ..."""
    comptime W = HVX_VECTOR_SIZE // size_of[Int32]()
    comptime B = 4
    var lanes = iota[DType.int32, W]()
    var one = SIMD[DType.int32, W](1)
    var zero = SIMD[DType.int32, W](0)
    var n_vec = ceildiv(num_experts, W)
    var n_slot_vec = ceildiv(n, W)
    var esi_i = expert_start_indices.unsafe_bitcast[Int32]()
    for v0 in range(tid, n_vec, NUM_COMPUTE_THREADS * B):
        var ids = StaticTuple[SIMD[DType.int32, W], B](fill=zero)
        var below = StaticTuple[SIMD[DType.int32, W], B](fill=zero)
        comptime for i in range(B):
            ids[i] = lanes + Int32((v0 + i * NUM_COMPUTE_THREADS) * W)
        for a in range(n_slot_vec):
            var slots = router_idx.unsafe_load[width=W](a * W)
            comptime for l in range(W):
                if a * W + l < n:
                    var s = SIMD[DType.int32, W](slots[l])
                    comptime for i in range(B):
                        below[i] += s.lt(ids[i]).select(one, zero)
        comptime for i in range(B):
            var v = v0 + i * NUM_COMPUTE_THREADS
            if v < n_vec:
                esi_i.unsafe_store[width=W](v * W, below[i])
                expert_ids.unsafe_store[width=W](v * W, ids[i])
    if tid == 0:
        for e in range(n_vec * W, ceildiv(num_experts + 1, W) * W):
            esi_i.unsafe_store(e, Int32(n))
    for a in range(tid, n_slot_vec, NUM_COMPUTE_THREADS):
        var mine = router_idx.unsafe_load[width=W](a * W)
        var slot_id = lanes + Int32(a * W)
        var place = zero
        for b in range(n_slot_vec):
            if b == a:
                continue
            var slots = router_idx.unsafe_load[width=W](b * W)
            comptime for l in range(W):
                if b * W + l < n:
                    var s = SIMD[DType.int32, W](slots[l])
                    # Earlier slots rank before an equal expert.
                    place += (s.le(mine) if b < a else s.lt(mine)).select(
                        one, zero
                    )
        var slots = router_idx.unsafe_load[width=W](a * W)
        comptime for l in range(W):
            if a * W + l < n:
                var s = SIMD[DType.int32, W](slots[l])
                place += (
                    s.lt(mine) | (s.eq(mine) & slot_id.gt(Int32(a * W + l)))
                ).select(one, zero)
        restore_token_order.unsafe_bitcast[Int32]().unsafe_store[width=W](
            a * W, place
        )
        comptime for l in range(W):
            if a * W + l < n:
                token_expert_order.unsafe_store(
                    Int(place[l]), UInt32(a * W + l)
                )


@inline(.never)
def _counting_sort_stats(
    usage: U32Ptr, expert_start_indices: U32Ptr, num_experts: Int
):
    """The usage stats from the start indices (neighbours differ by the
    counts), after the sync that follows `_counting_sort_threads`."""
    comptime W = HVX_VECTOR_SIZE // size_of[Int32]()
    var esi_i = expert_start_indices.unsafe_bitcast[Int32]()
    var lanes = iota[DType.int32, W]()
    var zero = SIMD[DType.int32, W](0)
    var max_v = zero
    var active_v = zero
    for v in range(ceildiv(num_experts, W)):
        var c = esi_i.unsafe_load[width=W, alignment=4](
            v * W + 1
        ) - esi_i.unsafe_load[width=W](v * W)
        c = (lanes + Int32(v * W)).lt(Int32(num_experts)).select(c, zero)
        max_v = max(max_v, c)
        active_v = active_v + c.gt(0).select(SIMD[DType.int32, W](1), zero)
    usage.unsafe_store(0, UInt32(max_v.reduce_max()))
    usage.unsafe_store(1, UInt32(active_v.reduce_add()))


@inline(.never)
def _route_phase[
    num_cores: Int,
    TOP_K: Int,
    tables_resident: Bool = False,
    t1_no_gather: Bool = False,
    vector_sort: Bool = False,
    no_gather: Bool = False,
](
    router_idx: I32Ptr,
    router_weight: F16Ptr,
    expert_start_indices: U32Ptr,
    expert_ids: I32Ptr,
    restore_token_order: U32Ptr,
    token_expert_order: U32Ptr,
    expert_in: F16Ptr,
    scores: F16Ptr,
    x: F16Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
):
    """Phase 2: every core routes all `rows` rows and sorts the slots by
    expert in its own VTCM; core 0 writes the routing tables out, and the
    workers of every core gather the expert-order rows `expert_in[p] =
    x[token_expert_order[p] // TOP_K]`, each worker's rows in one burst
    (`glm53/moe_decode._route_phase`). With `no_gather` (needs
    `tables_resident`) no step gathers: phase 1 builds the routed rows in
    VTCM. HVX threads only."""
    comptime assert (
        not no_gather or tables_resident
    ), "no_gather leaves the routing in the resident tables only"
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        # Measurement build only: the DMA thread skips the phase but reaches
        # each of its stages.
        glm53_stamp(ST_QE_TOPK)
        glm53_stamp(ST_QE_SORT)
        glm53_stamp(ST_QE_TABLES)
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var total = rows * TOP_K

    var vtcm = VTCMAllocator()
    var sc = vtcm.alloc(_vtcm(rows * E * 2)).unsafe_bitcast[Float16]()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * 2 * HVX_VECTOR_SIZE)
    var vals = mine.unsafe_offset(tid * 2 * HVX_VECTOR_SIZE).unsafe_bitcast[
        Float16
    ]()
    var vidx = mine.unsafe_offset(
        tid * 2 * HVX_VECTOR_SIZE + HVX_VECTOR_SIZE
    ).unsafe_bitcast[Int32]()
    var idx = vtcm.alloc(_vtcm(total * 4)).unsafe_bitcast[Int32]()
    var key_words = ceildiv(E, HVX_VECTOR_SIZE // 4) * (HVX_VECTOR_SIZE // 4)
    var keys = vtcm.alloc(
        _vtcm(NUM_COMPUTE_THREADS * key_words * 4)
    ).unsafe_bitcast[UInt32]()
    var w: F16Ptr
    var restore: U32Ptr
    var esi: U32Ptr
    var eid: I32Ptr
    comptime if tables_resident:
        w = _qe_tables_weight()
        restore = _qe_tables_restore()
        esi = _qe_tables_esi()
        eid = _qe_tables_eid(E)
    else:
        w = vtcm.alloc(_vtcm(total * 2)).unsafe_bitcast[Float16]()
        restore = vtcm.alloc(_vtcm(total * 4)).unsafe_bitcast[UInt32]()
        esi = vtcm.alloc(_vtcm((E + 1) * 4)).unsafe_bitcast[UInt32]()
        eid = vtcm.alloc(_vtcm((E + 1) * 4)).unsafe_bitcast[Int32]()
    var teo = vtcm.alloc(_vtcm(total * 4)).unsafe_bitcast[UInt32]()
    var cursor = vtcm.alloc(_vtcm((E + 1) * 4)).unsafe_bitcast[UInt32]()
    var usage = vtcm.alloc(_vtcm(2 * 4)).unsafe_bitcast[UInt32]()

    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(0),
                scores.unsafe_bitcast[UInt8](),
                rows * E * 2,
                sc.unsafe_bitcast[UInt8](),
                0,
            )
        )
    sync_hvx_threads(UInt32(tid))

    for r in range(tid, rows, NUM_COMPUTE_THREADS):
        # The row is this thread's alone (and its key buffer).
        _topk_row_keyed[TOP_K](
            sc.unsafe_offset(r * E),
            keys.unsafe_offset(tid * key_words),
            vals,
            vidx,
            E,
        )
        _softmax_top_k[TOP_K](w.unsafe_offset(r * TOP_K), vals)
        for k in range(TOP_K):
            idx.unsafe_offset(r * TOP_K + k)[] = vidx.unsafe_offset(k)[]
    sync_hvx_threads(UInt32(tid))
    glm53_stamp(ST_QE_TOPK)
    if rows == 1:
        # One row's top-k experts are distinct: a rank per slot, and the
        # start indices written a vector at a time (same tables as
        # `_counting_sort`; repeated experts fall back to it inside).
        if tid == 0:
            _counting_sort_distinct[TOP_K](
                teo, esi, restore, eid, usage, cursor, idx, E
            )
    else:
        comptime if vector_sort:
            _counting_sort_threads(teo, esi, restore, eid, idx, total, E, tid)
        else:
            if tid == 0:
                _counting_sort(
                    teo, esi, restore, eid, usage, cursor, idx, total, E
                )
    sync_hvx_threads(UInt32(tid))
    comptime if vector_sort:
        if rows != 1 and tid == 0:
            _counting_sort_stats(usage, esi, E)
    glm53_stamp(ST_QE_SORT)

    comptime if tables_resident:
        if nsp_id == 0 and tid == 0:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    idx.unsafe_bitcast[UInt8](),
                    total * 4,
                    router_idx.unsafe_bitcast[UInt8](),
                    0,
                )
            )
    else:
        if nsp_id == 0 and tid == 0:
            var h_idx = DMAOps.submit_linear_copy(
                UInt32(0),
                idx.unsafe_bitcast[UInt8](),
                total * 4,
                router_idx.unsafe_bitcast[UInt8](),
                0,
            )
            var h_w = DMAOps.submit_linear_copy(
                UInt32(0),
                w.unsafe_bitcast[UInt8](),
                total * 2,
                router_weight.unsafe_bitcast[UInt8](),
                0,
            )
            var h_teo = DMAOps.submit_linear_copy(
                UInt32(0),
                teo.unsafe_bitcast[UInt8](),
                total * 4,
                token_expert_order.unsafe_bitcast[UInt8](),
                0,
            )
            var h_restore = DMAOps.submit_linear_copy(
                UInt32(0),
                restore.unsafe_bitcast[UInt8](),
                total * 4,
                restore_token_order.unsafe_bitcast[UInt8](),
                0,
            )
            var h_esi = DMAOps.submit_linear_copy(
                UInt32(0),
                esi.unsafe_bitcast[UInt8](),
                (E + 1) * 4,
                expert_start_indices.unsafe_bitcast[UInt8](),
                0,
            )
            var h_eid = DMAOps.submit_linear_copy(
                UInt32(0),
                eid.unsafe_bitcast[UInt8](),
                E * 4,
                expert_ids.unsafe_bitcast[UInt8](),
                0,
            )
            _ = DMAOps.wait(h_idx)
            _ = DMAOps.wait(h_w)
            _ = DMAOps.wait(h_teo)
            _ = DMAOps.wait(h_restore)
            _ = DMAOps.wait(h_esi)
            _ = DMAOps.wait(h_eid)

    var gathered = total
    comptime if t1_no_gather:
        if rows == 1:
            gathered = 0
    comptime if no_gather:
        gathered = 0
    # A worker's rows go out as one burst, then one wait for the engine.
    var workers = effective_num_cores * NUM_COMPUTE_THREADS
    var first_p = nsp_id + effective_num_cores * tid
    for p in range(first_p, gathered, workers):
        var t = Int(teo.unsafe_offset(p)[]) // TOP_K
        _ = DMAOps.submit_linear(
            UInt32(tid),
            x.unsafe_offset(t * hidden).unsafe_bitcast[UInt8](),
            UInt32(hidden * 2),
            expert_in.unsafe_offset(p * hidden).unsafe_bitcast[UInt8](),
            False,
            0,
        )
    if first_p < gathered:
        _ = hexagon_dm_wait()
    glm53_stamp(ST_QE_TABLES)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _zero_f16(dst: F16Ptr, count: Int):
    """Zeroes `count` fp16 lanes of VTCM, whole vectors (`count` a multiple
    of `_VEC_W`)."""
    for i in range(0, count, _VEC_W):
        dst.unsafe_store[width=_VEC_W](i, SIMD[DType.float16, _VEC_W](0))


@__llvm_metadata(`llvm.hexagon_hvx`)
def _silu_product_rows(act: F16Ptr, gate: F16Ptr, up: F16Ptr, count: Int):
    """`act = silu(gate) * up` over `count` lanes, whole vectors; zero pad
    lanes stay zero (`silu(0) * 0`)."""
    var one = SIMD[DType.float16, _VEC_W](1.0)
    for i in range(0, count, _VEC_W):
        act.unsafe_store[width=_VEC_W](
            i,
            ffn_silu[_VEC_W](
                gate.unsafe_load[width=_VEC_W](i),
                up.unsafe_load[width=_VEC_W](i),
                one,
            ),
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _shared_down_rows(
    output: F16Ptr,
    routed: F16Ptr,
    act: F16Ptr,
    w: F16Ptr,
    scale: F16Ptr,
    rows: Int,
    cols: Int,
    k_padded: Int,
):
    """`out[m, j] = routed[m, j] + scale[m] * (act[m] . w[j])` for this
    worker's `cols` output columns, every step rounded to fp16 as the
    separate ops round it: the down GEMV's fp32 dot product, the gate's
    multiply, the add."""
    var k_vecs = k_padded // _VEC_W
    for j in range(cols):
        var w_row = w.unsafe_offset(j * k_padded)
        for m in range(rows):
            var a_row = act.unsafe_offset(m * k_padded)
            var acc = SIMD[DType.float32, _VEC_W](0)
            for kv in range(k_vecs):
                var off = kv * _VEC_W
                acc = fmac_sf_hf[DType.float16, _VEC_W](
                    acc,
                    a_row.unsafe_load[width=_VEC_W](off),
                    w_row.unsafe_load[width=_VEC_W](off),
                )
            var down = reduce_add(acc)[0].cast[DType.float16]()
            var shared = (
                Float32(scale.unsafe_offset(m)[]) * Float32(down)
            ).cast[DType.float16]()
            output.unsafe_offset(m * cols + j)[] = (
                Float32(routed.unsafe_offset(m * cols + j)[]) + Float32(shared)
            ).cast[DType.float16]()


@inline(.never)
def _shared_down_phase[
    num_cores: Int
](
    output: F16Ptr,
    routed: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_scale: F16Ptr,
    w_down: F16Ptr,
    rows: Int,
    hidden: Int,
    shared_dim: Int,
):
    """Phase 5: the shared expert's down projection over the silu product,
    scaled by its sigmoid gate and added to the routed sum, into `output`.

    The gate's logit arrives raw from phase 1; its sigmoid is taken here in
    fp32 and rounded to fp16. Workers (NSP-major, as the GEMVs deal them)
    own runs of `_COL_GROUP` output columns; each core builds every row's
    product, zero-padded to a whole vector, in its own VTCM. HVX threads
    only; every DDR access is a transfer."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var workers = effective_num_cores * NUM_COMPUTE_THREADS
    var k_padded = align_up(shared_dim, _VEC_W)
    var groups = split_range(
        nsp_id + effective_num_cores * tid, hidden // _COL_GROUP, workers
    )
    var col0 = groups[0] * _COL_GROUP
    var cols = (groups[1] - groups[0]) * _COL_GROUP
    var max_cols = ceildiv(hidden // _COL_GROUP, workers) * _COL_GROUP

    var vtcm = VTCMAllocator()
    var gate = vtcm.alloc(_vtcm(rows * k_padded * 2)).unsafe_bitcast[Float16]()
    var up = vtcm.alloc(_vtcm(rows * k_padded * 2)).unsafe_bitcast[Float16]()
    var act = vtcm.alloc(_vtcm(rows * k_padded * 2)).unsafe_bitcast[Float16]()
    var scale = vtcm.alloc(_vtcm(rows * 2)).unsafe_bitcast[Float16]()
    var per_thread = _vtcm(max_cols * k_padded * 2) + 2 * _vtcm(
        rows * max_cols * 2
    )
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var w = mine.unsafe_bitcast[Float16]()
    var r_v = mine.unsafe_offset(_vtcm(max_cols * k_padded * 2)).unsafe_bitcast[
        Float16
    ]()
    var o_v = mine.unsafe_offset(
        _vtcm(max_cols * k_padded * 2) + _vtcm(rows * max_cols * 2)
    ).unsafe_bitcast[Float16]()

    if tid == 0:
        _zero_f16(gate, rows * k_padded)
        _zero_f16(up, rows * k_padded)
        var h_g = DMAOps.submit_2d_unsafe(
            UInt32(0),
            sh_gate.unsafe_bitcast[UInt8](),
            gate.unsafe_bitcast[UInt8](),
            UInt32(rows),
            UInt32(shared_dim * 2),
            UInt32(k_padded * 2),
            UInt32(shared_dim * 2),
            True,
            0,
        )
        var h_u = DMAOps.submit_2d_unsafe(
            UInt32(0),
            sh_up.unsafe_bitcast[UInt8](),
            up.unsafe_bitcast[UInt8](),
            UInt32(rows),
            UInt32(shared_dim * 2),
            UInt32(k_padded * 2),
            UInt32(shared_dim * 2),
            True,
            0,
        )
        var h_s = DMAOps.submit_linear(
            UInt32(0),
            sh_scale.unsafe_bitcast[UInt8](),
            UInt32(rows * 2),
            scale.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = DMAOps.wait(h_g)
        _ = DMAOps.wait(h_u)
        _ = DMAOps.wait(h_s)
        _silu_product_rows(act, gate, up, rows * k_padded)
        for m in range(rows):
            var z = Float32(scale.unsafe_offset(m)[])
            var e = exp(-abs(z))
            var s = Float32(1.0) / (1 + e) if z >= 0 else e / (1 + e)
            scale.unsafe_offset(m)[] = s.cast[DType.float16]()
    if cols > 0:
        _zero_f16(w, cols * k_padded)
        var h_w = DMAOps.submit_2d_unsafe(
            UInt32(tid),
            w_down.unsafe_offset(col0 * shared_dim).unsafe_bitcast[UInt8](),
            w.unsafe_bitcast[UInt8](),
            UInt32(cols),
            UInt32(shared_dim * 2),
            UInt32(k_padded * 2),
            UInt32(shared_dim * 2),
            True,
            0,
        )
        var h_r = DMAOps.submit_2d_unsafe(
            UInt32(tid),
            routed.unsafe_offset(col0).unsafe_bitcast[UInt8](),
            r_v.unsafe_bitcast[UInt8](),
            UInt32(rows),
            UInt32(cols * 2),
            UInt32(cols * 2),
            UInt32(hidden * 2),
            True,
            0,
        )
        _ = DMAOps.wait(h_w)
        _ = DMAOps.wait(h_r)
    sync_hvx_threads(UInt32(tid))
    if cols <= 0:
        return
    _shared_down_rows(o_v, r_v, act, w, scale, rows, cols, k_padded)
    _ = DMAOps.wait(
        DMAOps.submit_2d_unsafe(
            UInt32(tid),
            o_v.unsafe_bitcast[UInt8](),
            output.unsafe_offset(col0).unsafe_bitcast[UInt8](),
            UInt32(rows),
            UInt32(cols * 2),
            UInt32(hidden * 2),
            UInt32(cols * 2),
            True,
            0,
        )
    )


@inline(.never)
def _gemv_phase_shared_mxfp6[
    num_cores: Int,
    max_rows: Int,
    router_mxfp6: Bool = False,
    mx8: Bool = False,
](
    scores: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_scale: F16Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    w_gate: U8Ptr,
    w_up: U8Ptr,
    w_scale: F16Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
    shared_stride: Int,
):
    """Phase 1 with the shared gate and up as MXFP6 GEMVs (MXFP8 with `mx8`,
    `w_fmt` bit 2: the grids of `moe_shared_gu8`)."""
    comptime if router_mxfp6:
        _gemv_mxfp6_rows[num_cores, max_rows](
            scores, x, router_w.unsafe_bitcast[UInt8](), rows, hidden, E
        )
    else:
        _route_phase_gemv[num_cores](scores, x, router_w, rows, hidden, E)
    core_barrier()
    comptime if mx8:
        _gemv_mxfp8_rows[num_cores, max_rows](
            sh_gate, x, w_gate, rows, hidden, shared_stride
        )
    else:
        _gemv_mxfp6_rows[num_cores, max_rows](
            sh_gate, x, w_gate, rows, hidden, shared_stride
        )
    core_barrier()
    comptime if mx8:
        _gemv_mxfp8_rows[num_cores, max_rows](
            sh_up, x, w_up, rows, hidden, shared_stride
        )
    else:
        _gemv_mxfp6_rows[num_cores, max_rows](
            sh_up, x, w_up, rows, hidden, shared_stride
        )
    core_barrier()
    _route_phase_gemv[num_cores](sh_scale, x, w_scale, rows, hidden, 1)
    _syncht()


@inline(.never)
def _gemv_phase_balanced[
    num_cores: Int, max_rows: Int
](
    scores: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    sh_scale: F16Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    w_gu8: U8Ptr,
    w_scale: F16Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
    shared_stride: Int,
):
    """`_gemv_phase_shared_mxfp6` (fp16 router, MXFP8 shared) as one stage on
    one staged `x`: the shared gate|up tiles (whole MX tiles, one list) go to
    the first workers, router rows plus the scale row."""
    comptime NT = NUM_COMPUTE_THREADS
    comptime win_chunks = LOOP_MXFP8_WIN_CHUNKS
    var tid = Int(npu_thread_idx())
    if tid >= NT:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var workers = cores * NT
    var me = Int(npu_core_idx()) + cores * tid
    var K = hidden
    debug_assert(K % _VEC_W == 0, "qwen4_exp moe balanced gemv: K % 64 != 0")
    var k_padded = align_up(K, _CHUNK_K)
    var a_row_bytes = align_up(k_padded * 2, HVX_VECTOR_SIZE)
    var tiles0 = shared_stride // _TILE_ROWS
    var n_tiles = 2 * tiles0
    var tile_workers = min(n_tiles, workers // 2)
    var row_workers = workers - tile_workers
    var items = E + 1
    var rows_cap = ceildiv(items, row_workers)
    debug_assert(
        rows_cap * K * 2 <= 65535,
        "qwen4_exp moe balanced gemv: row DMA > 64 KB",
    )
    var per_thread = align_up(
        max(2 * win_chunks * MX8_CHUNK_BYTES, rows_cap * K * 2),
        HVX_VECTOR_SIZE,
    )

    var vtcm = VTCMAllocator()
    var a_vtcm = vtcm.alloc(rows * a_row_bytes)
    var mine = vtcm.alloc(NT * per_thread).unsafe_offset(tid * per_thread)
    var acc_slot = (
        vtcm.alloc(NT * max_rows * _ACC_BYTES)
        .unsafe_offset(tid * max_rows * _ACC_BYTES)
        .unsafe_bitcast[Float32]()
    )
    assert_below_resident(vtcm.used())
    var a_f16 = a_vtcm.unsafe_bitcast[Float16]()

    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_2d_unsafe(
                UInt32(0),
                x.unsafe_bitcast[UInt8](),
                a_vtcm,
                UInt32(rows),
                UInt32(K * 2),
                UInt32(a_row_bytes),
                UInt32(K * 2),
                True,
                0,
            )
        )
        for m in range(rows):
            for k in range(K, k_padded):
                a_f16.unsafe_offset(m * (a_row_bytes // 2) + k)[] = 0
    sync_hvx_threads(UInt32(tid))

    if me < tile_workers:
        var per = n_tiles // tile_workers
        var extra = n_tiles - per * tile_workers
        var lo = me * per + min(me, extra)
        var hi = lo + per + (1 if me < extra else 0)
        comptime for m in range(1, max_rows + 1):
            if rows == m:
                gemv_mxfp8_batched_tiles[m, win_chunks](
                    sh_gate,
                    sh_up,
                    w_gu8,
                    tiles0,
                    lo,
                    hi,
                    a_f16,
                    a_row_bytes,
                    K,
                    mine,
                    acc_slot,
                    tid,
                )
    else:
        var rw = me - tile_workers
        var per = items // row_workers
        var extra = items - per * row_workers
        var lo = rw * per + min(rw, extra)
        var hi = lo + per + (1 if rw < extra else 0)
        var n_rows = max(0, min(hi, E) - lo)
        var has_scale = lo <= E and hi > E
        var h_w: UInt32 = 0
        var h_s: UInt32 = 0
        if n_rows > 0:
            h_w = DMAOps.submit_linear(
                UInt32(tid),
                router_w.unsafe_offset(lo * K).unsafe_bitcast[UInt8](),
                UInt32(n_rows * K * 2),
                mine,
                True,
                0,
            )
        if has_scale:
            h_s = DMAOps.submit_linear(
                UInt32(tid),
                w_scale.unsafe_bitcast[UInt8](),
                UInt32(K * 2),
                mine.unsafe_offset(n_rows * K * 2),
                True,
                0,
            )
        if n_rows > 0:
            _ = DMAOps.wait(h_w)
            _route_gemv_rows(
                scores,
                a_f16,
                mine.unsafe_bitcast[Float16](),
                rows,
                a_row_bytes // 2,
                K,
                E,
                lo,
                n_rows,
            )
        if has_scale:
            _ = DMAOps.wait(h_s)
            _route_gemv_rows(
                sh_scale,
                a_f16,
                mine.unsafe_offset(n_rows * K * 2).unsafe_bitcast[Float16](),
                rows,
                a_row_bytes // 2,
                K,
                1,
                0,
                1,
            )
    _syncht()


@inline(.never)
def _shared_act_phase(
    sh_act: F16Ptr,
    sh_gate: F16Ptr,
    sh_up: F16Ptr,
    rows: Int,
    shared_dim: Int,
    shared_stride: Int,
    core: Int = 0,
    thread: Int = 0,
    vtcm_skip: Int = 0,
):
    """Phase 5a: `sh_act[m, :S] = silu(gate[m]) * up[m]`, on one worker (`core`,
    `thread`; default core 0's first thread; a few rows of `S` values)."""
    if Int(npu_thread_idx()) != thread or Int(npu_core_idx()) != core:
        return
    var k_padded = align_up(shared_dim, _VEC_W)
    var count = rows * k_padded
    var vtcm = VTCMAllocator()
    if vtcm_skip > 0:
        _ = vtcm.alloc(vtcm_skip)
    var gate = vtcm.alloc(_vtcm(count * 2)).unsafe_bitcast[Float16]()
    var up = vtcm.alloc(_vtcm(count * 2)).unsafe_bitcast[Float16]()
    var act = vtcm.alloc(_vtcm(count * 2)).unsafe_bitcast[Float16]()
    assert_below_resident(vtcm.used())
    _zero_f16(gate, count)
    _zero_f16(up, count)
    var h_g = DMAOps.submit_2d_unsafe(
        UInt32(thread),
        sh_gate.unsafe_bitcast[UInt8](),
        gate.unsafe_bitcast[UInt8](),
        UInt32(rows),
        UInt32(shared_dim * 2),
        UInt32(k_padded * 2),
        UInt32(shared_stride * 2),
        True,
        0,
    )
    var h_u = DMAOps.submit_2d_unsafe(
        UInt32(thread),
        sh_up.unsafe_bitcast[UInt8](),
        up.unsafe_bitcast[UInt8](),
        UInt32(rows),
        UInt32(shared_dim * 2),
        UInt32(k_padded * 2),
        UInt32(shared_stride * 2),
        True,
        0,
    )
    _ = DMAOps.wait(h_g)
    _ = DMAOps.wait(h_u)
    _silu_product_rows(act, gate, up, count)
    _ = DMAOps.wait(
        DMAOps.submit_2d_unsafe(
            UInt32(thread),
            act.unsafe_bitcast[UInt8](),
            sh_act.unsafe_bitcast[UInt8](),
            UInt32(rows),
            UInt32(shared_dim * 2),
            UInt32(shared_dim * 2),
            UInt32(k_padded * 2),
            True,
            0,
        )
    )


@inline(.never)
def _shared_epilogue_phase[
    num_cores: Int
](
    output: F16Ptr,
    routed: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    rows: Int,
    hidden: Int,
):
    """Phase 5c: `output[m, j] = routed[m, j] + sigmoid(scale[m]) * down[m, j]`
    with the fp16 phase's roundings (the gate's sigmoid in fp32 rounded to
    fp16, the product, the sum)."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var workers = effective_num_cores * NUM_COMPUTE_THREADS
    var groups = split_range(
        nsp_id + effective_num_cores * tid, hidden // _COL_GROUP, workers
    )
    var col0 = groups[0] * _COL_GROUP
    var cols = (groups[1] - groups[0]) * _COL_GROUP
    if cols <= 0:
        return
    var max_cols = ceildiv(hidden // _COL_GROUP, workers) * _COL_GROUP
    var vtcm = VTCMAllocator()
    var per_thread = 3 * _vtcm(rows * max_cols * 2) + _vtcm(rows * 2)
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * per_thread).unsafe_offset(
        tid * per_thread
    )
    var tile = _vtcm(rows * max_cols * 2)
    var r_v = mine.unsafe_bitcast[Float16]()
    var d_v = mine.unsafe_offset(tile).unsafe_bitcast[Float16]()
    var o_v = mine.unsafe_offset(2 * tile).unsafe_bitcast[Float16]()
    var scale = mine.unsafe_offset(3 * tile).unsafe_bitcast[Float16]()
    var h_r = DMAOps.submit_2d_unsafe(
        UInt32(tid),
        routed.unsafe_offset(col0).unsafe_bitcast[UInt8](),
        r_v.unsafe_bitcast[UInt8](),
        UInt32(rows),
        UInt32(cols * 2),
        UInt32(cols * 2),
        UInt32(hidden * 2),
        True,
        0,
    )
    var h_d = DMAOps.submit_2d_unsafe(
        UInt32(tid),
        sh_down.unsafe_offset(col0).unsafe_bitcast[UInt8](),
        d_v.unsafe_bitcast[UInt8](),
        UInt32(rows),
        UInt32(cols * 2),
        UInt32(cols * 2),
        UInt32(hidden * 2),
        True,
        0,
    )
    var h_s = DMAOps.submit_linear(
        UInt32(tid),
        sh_scale.unsafe_bitcast[UInt8](),
        UInt32(rows * 2),
        scale.unsafe_bitcast[UInt8](),
        True,
        0,
    )
    _ = DMAOps.wait(h_r)
    _ = DMAOps.wait(h_d)
    _ = DMAOps.wait(h_s)
    for m in range(rows):
        var z = Float32(scale.unsafe_offset(m)[])
        var e = exp(-abs(z))
        var g = (Float32(1.0) / (1 + e) if z >= 0 else e / (1 + e)).cast[
            DType.float16
        ]()
        for j in range(cols):
            var shared = (
                Float32(g) * Float32(d_v.unsafe_offset(m * cols + j)[])
            ).cast[DType.float16]()
            o_v.unsafe_offset(m * cols + j)[] = (
                Float32(r_v.unsafe_offset(m * cols + j)[]) + Float32(shared)
            ).cast[DType.float16]()
    _ = DMAOps.wait(
        DMAOps.submit_2d_unsafe(
            UInt32(tid),
            o_v.unsafe_bitcast[UInt8](),
            output.unsafe_offset(col0).unsafe_bitcast[UInt8](),
            UInt32(rows),
            UInt32(cols * 2),
            UInt32(hidden * 2),
            UInt32(cols * 2),
            True,
            0,
        )
    )


@inline(.never)
def _gemv_phase_router_scale[
    num_cores: Int, max_rows: Int, router_mxfp6: Bool = False
](
    scores: F16Ptr,
    sh_scale: F16Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    w_scale: F16Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
):
    """`moe_impl=1`'s phase 1: the router logits and the shared expert's
    sigmoid-gate scale GEMV only -- two of `_gemv_phase_shared_mxfp6`'s four
    GEMVs."""
    comptime if router_mxfp6:
        _gemv_mxfp6_rows[num_cores, max_rows](
            scores, x, router_w.unsafe_bitcast[UInt8](), rows, hidden, E
        )
    else:
        _route_phase_gemv[num_cores](scores, x, router_w, rows, hidden, E)
    core_barrier()
    _route_phase_gemv[num_cores](sh_scale, x, w_scale, rows, hidden, 1)
    _syncht()


@inline(.never)
def _gemv_phase_scale_only[
    num_cores: Int
](sh_scale: F16Ptr, x: F16Ptr, w_scale: F16Ptr, rows: Int, hidden: Int):
    """The shared gate's scale GEMV alone, for a pass whose router scores
    the HMX arm already wrote."""
    _route_phase_gemv[num_cores](sh_scale, x, w_scale, rows, hidden, 1)
    _syncht()


@inline(.never)
def _route_scores_scale_vtcm_w[
    num_cores: Int
](
    scores: F16Ptr,
    sh_scale: F16Ptr,
    router_in: F16Ptr,
    router_w_vtcm: F16Ptr,
    w_scale: F16Ptr,
    num_rows: Int,
    K: Int,
    E: Int,
):
    """`_route_phase_gemv_vtcm_w` for the router, with the shared expert's gate
    scalar (`sh_scale[m] = x[m] . w_scale`, `_route_phase_gemv`'s one-column
    split: core 0, thread 0) computed in the same pass: one staging of `x`,
    the scale row's copy overlapping it, no barrier between the two. Scores
    and scalars equal the two calls'. HVX threads only."""
    var thread_id = Int(npu_thread_idx())
    if thread_id >= NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))
    var vtcm = VTCMAllocator()
    var a_row_bytes = align_up(K * 2, HVX_VECTOR_SIZE)
    var a_vtcm = vtcm.alloc(num_rows * a_row_bytes)
    var w_sc = vtcm.alloc(a_row_bytes)
    var rows_per_nsp = ceildiv(E, effective_num_cores)
    var rows_per_thread = ceildiv(rows_per_nsp, NUM_COMPUTE_THREADS)
    var gate_here = nsp_id == 0 and thread_id == 0

    if thread_id == 0:
        var ha = DMAOps.submit_2d_unsafe(
            0,
            router_in.unsafe_bitcast[UInt8](),
            a_vtcm,
            UInt32(num_rows),
            UInt32(K * 2),
            UInt32(a_row_bytes),
            UInt32(K * 2),
            True,
            0,
        )
        if gate_here:
            var hw = DMAOps.submit_linear(
                UInt32(0),
                w_scale.unsafe_bitcast[UInt8](),
                UInt32(K * 2),
                w_sc,
                True,
                0,
            )
            _ = DMAOps.wait(hw)
        _ = DMAOps.wait(ha)
    sync_hvx_threads(UInt32(thread_id))

    var nsp_start = nsp_id * rows_per_nsp
    var nsp_end = min(nsp_start + rows_per_nsp, E)
    var t_start = nsp_start + thread_id * rows_per_thread
    var n_count = min(t_start + rows_per_thread, nsp_end) - t_start
    if n_count > 0:
        _route_gemv_rows(
            scores,
            a_vtcm.unsafe_bitcast[Float16](),
            router_w_vtcm.unsafe_offset(t_start * K),
            num_rows,
            a_row_bytes // 2,
            K,
            E,
            t_start,
            n_count,
        )
    if gate_here:
        _route_gemv_rows(
            sh_scale,
            a_vtcm.unsafe_bitcast[Float16](),
            w_sc.unsafe_bitcast[Float16](),
            num_rows,
            a_row_bytes // 2,
            K,
            1,
            0,
            1,
        )


@inline(.never)
def _gemv_phase_router_scale_resident[
    num_cores: Int
](
    scores: F16Ptr,
    sh_scale: F16Ptr,
    x: F16Ptr,
    w_scale: F16Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
):
    """`_gemv_phase_router_scale` with the fp16 router slice already in
    `ROUTER_SLOT` (`moe_router_prefetch_begin`/`_wait`): the router GEMV's
    threads index the resident slice."""
    var lo = _router_slice_rows[num_cores](E)[0]
    var slice_base = F16Ptr(
        unsafe_from_address=Int(resident_slot[Float16, ROUTER_SLOT]())
        - lo * hidden * 2
    )
    _route_scores_scale_vtcm_w[num_cores](
        scores, sh_scale, x, slice_base, w_scale, rows, hidden, E
    )
    _syncht()


@inline(.never)
def _qwen_combine_phase[
    num_cores: Int,
    TOP_K: Int,
    tables_resident: Bool = False,
    fuse_shared: Bool = False,
](
    routed: F16Ptr,
    partials: F16Ptr,
    router_weight: F16Ptr,
    restore: U32Ptr,
    rows: Int,
    hidden: Int,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
):
    """`moe_impl=1`'s combine: `routed[t] = Σ_k w[t,k] *
    partials[restore[t*TOP_K+k]]` in fp32 over the fp16 expert-order partials
    `_layer_phase2_experts` produced, rounded to fp16."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var effective_num_cores = min(num_cores, Int(npu_num_cores()))
    var groups = split_range(
        Int(npu_core_idx()), hidden // _QE_SUM_LANES, effective_num_cores
    )
    var col0 = groups[0] * _QE_SUM_LANES
    var cols = (groups[1] - groups[0]) * _QE_SUM_LANES
    if cols <= 0:
        return
    var total = rows * TOP_K

    var vtcm = VTCMAllocator()
    var p_v = vtcm.alloc(_vtcm(total * cols * 2)).unsafe_bitcast[Float16]()
    var o_v = vtcm.alloc(_vtcm(rows * cols * 2)).unsafe_bitcast[Float16]()
    var d_v = vtcm.alloc(
        _vtcm(rows * cols * 2) if fuse_shared else 0
    ).unsafe_bitcast[Float16]()
    var sc_v = vtcm.alloc(_vtcm(rows * 2) if fuse_shared else 0).unsafe_bitcast[
        Float16
    ]()
    var w_v: F16Ptr
    var r_v: U32Ptr
    comptime if tables_resident:
        w_v = _qe_tables_weight()
        r_v = _qe_tables_restore()
    else:
        w_v = vtcm.alloc(_vtcm(total * 2)).unsafe_bitcast[Float16]()
        r_v = vtcm.alloc(_vtcm(total * 4)).unsafe_bitcast[UInt32]()
    # Each thread copies its share of the partial rows on its own DMA queue.
    var slots_per = ceildiv(total, NUM_COMPUTE_THREADS)
    var slot0 = tid * slots_per
    var n_slots = min(slots_per, total - slot0)
    var h_p: UInt32 = 0
    if n_slots > 0:
        h_p = DMAOps.submit_2d_unsafe(
            UInt32(tid),
            partials.unsafe_offset(slot0 * hidden + col0).unsafe_bitcast[
                UInt8
            ](),
            p_v.unsafe_offset(slot0 * cols).unsafe_bitcast[UInt8](),
            UInt32(n_slots),
            UInt32(cols * 2),
            UInt32(cols * 2),
            UInt32(hidden * 2),
            True,
            0,
        )
    if tid == 0:
        comptime if not tables_resident:
            var h_w = DMAOps.submit_linear_copy(
                UInt32(0),
                router_weight.unsafe_bitcast[UInt8](),
                total * 2,
                w_v.unsafe_bitcast[UInt8](),
                0,
            )
            var h_r = DMAOps.submit_linear_copy(
                UInt32(0),
                restore.unsafe_bitcast[UInt8](),
                total * 4,
                r_v.unsafe_bitcast[UInt8](),
                0,
            )
            _ = DMAOps.wait(h_w)
            _ = DMAOps.wait(h_r)
        comptime if fuse_shared:
            var h_d = DMAOps.submit_2d_unsafe(
                UInt32(0),
                sh_down.unsafe_offset(col0).unsafe_bitcast[UInt8](),
                d_v.unsafe_bitcast[UInt8](),
                UInt32(rows),
                UInt32(cols * 2),
                UInt32(cols * 2),
                UInt32(hidden * 2),
                True,
                0,
            )
            var h_s = DMAOps.submit_linear(
                UInt32(0),
                sh_scale.unsafe_bitcast[UInt8](),
                UInt32(rows * 2),
                sc_v.unsafe_bitcast[UInt8](),
                True,
                0,
            )
            _ = DMAOps.wait(h_d)
            _ = DMAOps.wait(h_s)
    if n_slots > 0:
        _ = DMAOps.wait(h_p)
    sync_hvx_threads(UInt32(tid))
    # Items are (row, column group), a contiguous run per thread so a row's
    # weights, slots and gate scalar are read once (scalar VTCM loads are
    # slow) and each group's arithmetic is the row-per-thread loop's.
    var n_groups = cols // _QE_SUM_LANES
    var n_items = rows * n_groups
    var per_thread = ceildiv(n_items, NUM_COMPUTE_THREADS)
    var wk = StaticTuple[Float32, TOP_K](fill=0)
    var rk = StaticTuple[Int, TOP_K](fill=0)
    var g = Float16(0)
    var cur_t = -1
    for item in range(tid * per_thread, min((tid + 1) * per_thread, n_items)):
        var t = item // n_groups
        var c = (item - t * n_groups) * _QE_SUM_LANES
        if t != cur_t:
            cur_t = t
            comptime for k in range(TOP_K):
                wk[k] = Float32(w_v.unsafe_offset(t * TOP_K + k)[])
                rk[k] = Int(r_v.unsafe_offset(t * TOP_K + k)[]) * cols
            comptime if fuse_shared:
                var z = Float32(sc_v.unsafe_offset(t)[])
                var e = exp(-abs(z))
                g = (Float32(1.0) / (1 + e) if z >= 0 else e / (1 + e)).cast[
                    DType.float16
                ]()
        var acc = SIMD[DType.float32, _QE_SUM_LANES](0)
        comptime for k in range(TOP_K):
            acc = (
                acc
                + SIMD[DType.float32, _QE_SUM_LANES](wk[k])
                * p_v.unsafe_offset(rk[k])
                .unsafe_load[width=_QE_SUM_LANES](c)
                .cast[DType.float32]()
            )
        var out = acc.cast[DType.float16]()
        comptime if fuse_shared:
            # Same roundings as the scalar loop: product, then sum, in fp16.
            var shared = (
                SIMD[DType.float32, _QE_SUM_LANES](Float32(g))
                * d_v.unsafe_offset(t * cols)
                .unsafe_load[width=_QE_SUM_LANES](c)
                .cast[DType.float32]()
            ).cast[DType.float16]()
            out = (
                out.cast[DType.float32]() + shared.cast[DType.float32]()
            ).cast[DType.float16]()
        o_v.unsafe_offset(t * cols).unsafe_store[width=_QE_SUM_LANES](c, out)
    sync_hvx_threads(UInt32(tid))
    var rows_per = ceildiv(rows, NUM_COMPUTE_THREADS)
    var row0 = tid * rows_per
    var n_rows = min(rows_per, rows - row0)
    if n_rows > 0:
        _ = DMAOps.wait(
            DMAOps.submit_2d_unsafe(
                UInt32(tid),
                o_v.unsafe_offset(row0 * cols).unsafe_bitcast[UInt8](),
                routed.unsafe_offset(row0 * hidden + col0).unsafe_bitcast[
                    UInt8
                ](),
                UInt32(n_rows),
                UInt32(cols * 2),
                UInt32(hidden * 2),
                UInt32(cols * 2),
                True,
                0,
            )
        )


@inline(.always)
def moe_half_body[
    num_cores: Int,
    TOP_K: Int,
    shared_mxfp6: Bool = False,
    router_mxfp6: Bool = False,
    own_trace: Bool = False,
    shared_prefetched: Bool = False,
    moe_impl: Int = 0,
    qe_tables_resident: Bool = True,
    qe_x_routed: Bool = True,
    split_ar: Bool = False,
    w_e: Int = FFN_W_MXFP6,
    shared_mx8: Bool = False,
    router_prefetched: Bool = False,
    shared_resident: Bool = False,
    router_wide: Bool = False,
](
    output_all: F16Ptr,
    router_idx_all: I32Ptr,
    arena: U8Ptr,
    x_all: F16Ptr,
    router_w: F16Ptr,
    w_sh_gate: U8Ptr,
    w_sh_up: U8Ptr,
    w_sh_down: U8Ptr,
    w_sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    rows_all: Int,
    hidden: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Phases 1-6 of the module docstring on `x_all [rows_all, hidden]`, the
    allreduced block output in `output_all`. `moe_impl=1` takes every row in
    one pass; otherwise passes of the arm's cap, global barriers between."""
    comptime assert (
        shared_mxfp6 or not router_mxfp6
    ), "an MXFP6 router is only wired with the MXFP6 shared expert"
    comptime assert (
        not shared_prefetched or not shared_mxfp6
    ), "the shared-expert VTCM prefetch is only wired for the fp16 arm"
    comptime assert (
        moe_impl == 0 or shared_mxfp6
    ), "moe_impl=1 (FFN Mega) requires the packed MXFP6 shared expert"
    comptime assert moe_impl == 0 or not shared_prefetched, (
        "moe_impl=1 streams the shared weights itself; shared_prefetched does"
        " not apply"
    )
    comptime assert not (
        split_ar and own_trace
    ), "a split allreduce ends after the body, past its own trace"
    comptime assert (
        not shared_mx8 or shared_mxfp6
    ), "MXFP8 shared grids ride the packed shared-expert arms"
    comptime assert not router_prefetched or (
        moe_impl == 1 and not router_mxfp6
    ), "the router prefetch is wired for moe_impl=1 with the fp16 router"
    comptime assert not shared_resident or (
        moe_impl == 1 and shared_mx8
    ), "the resident shared expert is wired for moe_impl=1 with MXFP8 grids"
    comptime w_s = FFN_W_MXFP8 if shared_mx8 else FFN_W_MXFP6
    # The all-MXFP6 pair takes `_phase1_tiles`'s default-grid code, which has
    # one window size.
    comptime p1_scale = QE_P1_WIN_SCALE if (
        w_s != FFN_W_MXFP6 or w_e != FFN_W_MXFP6
    ) else 1
    comptime act = get_ffn_activation["silu", Float32(0.0), Float32(0.0)]
    comptime max_rows = qwen4_exp_moe_max_rows[TOP_K]
    # The MXFP6 router GEMV takes at most `max_rows` rows a call.
    comptime pass_rows = QWEN4_EXP_MOE_MAX_ROWS if (
        moe_impl == 1 and not router_mxfp6
    ) else max_rows
    comptime assert (
        pass_rows * TOP_K <= TABLES_MAX_SLOTS
    ), "a MoE pass's routed slots outgrow the resident routing tables"
    var s = MoeLayerScratch(
        pass_rows,
        TOP_K,
        hidden,
        E,
        moe_dim,
        shared_dim,
        shared_mxfp6,
        moe_impl == 1,
        router_wide,
    )
    var scores = region[Float16](arena, s.scores)
    var sh_gate = region[Float16](arena, s.sh_gate)
    var sh_up = region[Float16](arena, s.sh_up)
    var sh_scale = region[Float16](arena, s.sh_scale)
    var router_weight = region[Float16](arena, s.router_weight)
    var expert_start = region[UInt32](arena, s.expert_start)
    var expert_ids = region[Int32](arena, s.expert_ids)
    var restore = region[UInt32](arena, s.restore)
    var token_order = region[UInt32](arena, s.token_order)
    var expert_in = region[Float16](arena, s.expert_in)
    var gate_up = region[Float16](arena, s.gate_up)
    var routed = region[Float16](arena, s.routed)
    var shared_stride = align_up(shared_dim, _TILE_ROWS)

    comptime if own_trace:
        glm53_stamp_open(arena.unsafe_offset(s.total))
    # Past the router's crossover one HMX GEMM scores every row up front (its
    # VTCM stays below `RESIDENT_BASE`); the passes then skip the router GEMV.
    var router_hmx = False
    comptime if moe_impl == 1 and router_wide:
        router_hmx = (
            not router_mxfp6 and dense_arm(STAGE_ROUTER, rows_all) == ARM_HMX
        )
        if router_hmx:
            decode_hmx_router[num_cores](
                scores, x_all, router_w, rows_all, hidden, E
            )
    # Passes of at most `pass_rows` rows reuse the scratch and VTCM; a barrier
    # keeps one pass's arena reads ahead of the next pass's writes.
    for pass_idx in range(ceildiv(rows_all, pass_rows)):
        var row0 = pass_idx * pass_rows
        var rows = min(pass_rows, rows_all - row0)
        var x = x_all.unsafe_offset(row0 * hidden)
        var output = output_all.unsafe_offset(row0 * hidden)
        var router_idx = router_idx_all.unsafe_offset(row0 * TOP_K)
        var scores_p = scores
        if router_hmx:
            scores_p = scores.unsafe_offset(row0 * E)
        var total = rows * TOP_K
        if pass_idx > 0:
            global_barrier[num_cores]()
        comptime if moe_impl == 1:
            var n_shared = 2 * align_up(shared_dim, _TILE_ROWS)
            var n_expert = 2 * align_up(moe_dim, _TILE_ROWS)
            var tab_esi = expert_start
            var tab_eid = expert_ids
            var tab_restore = restore
            # Phase 1 copies the routed rows from `x` in VTCM; nothing gathers.
            comptime from_x = qe_tables_resident and qe_x_routed
            comptime if qe_tables_resident:
                tab_esi = _qe_tables_esi()
                tab_eid = _qe_tables_eid(E)
                tab_restore = _qe_tables_restore()
                var below = Int(_qe_tables_slot()) - Int(
                    qshim_get_base_vtcm_addr()
                )
                comptime if router_prefetched:
                    # The resident `ROUTER_SLOT` must survive the phases.
                    below = min(below, RESIDENT_BASE)
                debug_assert(
                    E <= _QE_TABLES_MAX_EXPERTS
                    and _phase1_vtcm_bytes(
                        hidden,
                        E,
                        rows + total,
                        w_s != FFN_W_MXFP6 or w_e != FFN_W_MXFP6,
                        win_scale=p1_scale,
                        list_rows=True,
                    )
                    <= below
                    and _phase2_experts_vtcm_bytes[w_s, w_e](
                        min(num_cores, Int(npu_num_cores()))
                        * NUM_COMPUTE_THREADS,
                        hidden,
                        shared_dim,
                        moe_dim,
                        E,
                        rows,
                        total,
                    )
                    <= below,
                    "qwen4_exp moe: a phase's VTCM reaches TABLES_SLOT",
                )
            if router_hmx:
                _gemv_phase_scale_only[num_cores](
                    sh_scale, x, w_sh_scale, rows, hidden
                )
            else:
                comptime if router_prefetched:
                    _gemv_phase_router_scale_resident[num_cores](
                        scores_p, sh_scale, x, w_sh_scale, rows, hidden, E
                    )
                else:
                    _gemv_phase_router_scale[num_cores, max_rows, router_mxfp6](
                        scores_p,
                        sh_scale,
                        x,
                        router_w,
                        w_sh_scale,
                        rows,
                        hidden,
                        E,
                    )
            glm53_stamp(ST_QE_GEMV)
            global_barrier[num_cores]()
            glm53_stamp(ST_QE_BAR_GEMV)
            _route_phase[
                num_cores,
                TOP_K,
                qe_tables_resident,
                qe_x_routed,
                True,
                no_gather=from_x,
            ](
                router_idx,
                router_weight,
                expert_start,
                expert_ids,
                restore,
                token_order,
                expert_in,
                scores_p,
                x,
                rows,
                hidden,
                E,
            )
            # Without a gather each core reads only its own tables and `x`, so
            # a core barrier suffices; the global barrier's count is uniform.
            comptime if from_x:
                core_barrier()
            else:
                global_barrier[num_cores]()
            glm53_stamp(ST_QE_BAR_ROUTE)
            var qe_gu_s = region[Float16](arena, s.qe_gu_s)
            var qe_partials = region[Float16](arena, s.qe_partials)
            var sh_down = region[Float16](arena, s.sh_down)
            # MXFP8 shared grids arrive as one operand, the gate grid then the up
            # grid (`moe_shared_gu8`), which is the combined grid's layout.
            var w_sgu = w_sh_gate_up
            comptime if shared_mx8:
                w_sgu = w_sh_gate
            # The resident shared expert's region: gate|up slots, then the
            # threads' down runs (`moe_shared_prefetch_begin`).
            var sh_off = 0
            var sh_stride = 0
            var sh_down_off = 0
            comptime if shared_resident:
                var g = _shared_resident_geometry[w_s, num_cores](
                    hidden, shared_dim
                )
                sh_off = _shared_resident_off()
                sh_stride = g[1]
                sh_down_off = sh_off + g[5] * g[1]
            _layer_phase1[
                num_cores,
                w_s,
                w_e,
                False,
                vtcm_tables=qe_tables_resident,
                x_routed_at_t1=qe_x_routed,
                win_scale=p1_scale,
                list_rows=True,
                routed_from_x=from_x,
                shared_vtcm=shared_resident,
            ](
                qe_gu_s,
                gate_up,
                x,
                expert_in,
                w_sgu,
                w_gate_up,
                w_sgu,
                w_gate_up,
                tab_esi,
                tab_eid,
                E,
                hidden,
                n_shared,
                n_expert,
                rows,
                total,
                x_restore=tab_restore,
                top_k=TOP_K,
                shared_vtcm_off=sh_off,
                shared_vtcm_stride=sh_stride,
            )
            glm53_stamp(ST_QE_GUP)
            global_barrier[num_cores]()
            glm53_stamp(ST_QE_BAR_GUP)
            _layer_phase2_experts[
                num_cores,
                1.0,
                1.0,
                act,
                act,
                w_s,
                w_e,
                vtcm_tables=qe_tables_resident,
                span_windows=QE_P2_SPAN_WINDOWS,
                shared_vtcm=shared_resident,
                early_spans=qe_tables_resident and QE_EARLY_SPANS,
            ](
                sh_down,
                qe_partials,
                qe_gu_s,
                gate_up,
                w_sh_down,
                w_down,
                tab_esi,
                tab_eid,
                E,
                hidden,
                shared_dim,
                moe_dim,
                rows,
                total,
                shared_vtcm_off=sh_down_off,
            )
            glm53_stamp(ST_QE_DOWN)
            global_barrier[num_cores]()
            glm53_stamp(ST_QE_BAR_DOWN)
            # The combine adds the sigmoid-scaled shared output itself and
            # writes the block output: no epilogue phase, no barrier.
            _qwen_combine_phase[num_cores, TOP_K, qe_tables_resident, True](
                output,
                qe_partials,
                router_weight,
                restore,
                rows,
                hidden,
                sh_down,
                sh_scale,
            )
            glm53_stamp(ST_QE_SLOTMAP)
            glm53_stamp(ST_QE_SHARED)
        else:
            comptime if shared_mxfp6 and shared_mx8 and not router_mxfp6:
                _gemv_phase_balanced[num_cores, max_rows](
                    scores,
                    sh_gate,
                    sh_up,
                    sh_scale,
                    x,
                    router_w,
                    w_sh_gate,
                    w_sh_scale,
                    rows,
                    hidden,
                    E,
                    shared_stride,
                )
            elif shared_mxfp6:
                var w_up = w_sh_up
                comptime if shared_mx8:
                    # One operand holds gate then up: the up grid starts after
                    # the gate grid (`[shared_dim, hidden]`, 3 tiles).
                    w_up = w_sh_gate.unsafe_offset(
                        mx8_grid_bytes(shared_dim, hidden)
                    )
                _gemv_phase_shared_mxfp6[
                    num_cores, max_rows, router_mxfp6, shared_mx8
                ](
                    scores,
                    sh_gate,
                    sh_up,
                    sh_scale,
                    x,
                    router_w,
                    w_sh_gate,
                    w_up,
                    w_sh_scale,
                    rows,
                    hidden,
                    E,
                    shared_stride,
                )
            elif shared_prefetched:
                _gemv_phase_prefetched[num_cores](
                    scores,
                    sh_gate,
                    sh_up,
                    sh_scale,
                    x,
                    router_w,
                    w_sh_scale,
                    rows,
                    hidden,
                    E,
                    shared_dim,
                )
            else:
                _gemv_phase[num_cores](
                    scores,
                    sh_gate,
                    sh_up,
                    sh_scale,
                    x,
                    router_w,
                    w_sh_gate.unsafe_bitcast[Float16](),
                    w_sh_up.unsafe_bitcast[Float16](),
                    w_sh_scale,
                    rows,
                    hidden,
                    E,
                    shared_dim,
                )
            glm53_stamp(ST_QE_GEMV)
            global_barrier[num_cores]()
            glm53_stamp(ST_QE_BAR_GEMV)
            _route_phase[num_cores, TOP_K](
                router_idx,
                router_weight,
                expert_start,
                expert_ids,
                restore,
                token_order,
                expert_in,
                scores,
                x,
                rows,
                hidden,
                E,
            )
            global_barrier[num_cores]()
            glm53_stamp(ST_QE_BAR_ROUTE)
            comptime if w_e == FFN_W_MXFP4:
                # MXFP4 routed experts (w_fmt bit 1): the grouped GEMV's MXFP4
                # kernel (same ABI, 2,176 B chunks) and the down arm's MXFP4 fold.
                grouped_gemv_mxfp4_kernel[
                    num_cores, rows_max=FFN_GEMV_ARM_MAX_ROWS
                ](
                    gate_up,
                    expert_in,
                    w_gate_up,
                    expert_start,
                    expert_ids,
                    E,
                    total,
                    hidden,
                    2 * align_up(moe_dim, _TILE_ROWS),
                    # Unread: this call never gathers.
                    expert_start,
                )
            else:
                grouped_gemv_mxfp6_kernel[
                    num_cores, rows_max=FFN_GEMV_ARM_MAX_ROWS
                ](
                    gate_up,
                    expert_in,
                    w_gate_up,
                    expert_start,
                    expert_ids,
                    E,
                    total,
                    hidden,
                    2 * align_up(moe_dim, _TILE_ROWS),
                )
            comptime if shared_mxfp6:
                # The last worker has the fewest GEMV tiles: it builds `sh_act`
                # here, past the GEMV's VTCM, instead of core 0 after the combine.
                var skip: Int
                comptime if w_e == FFN_W_MXFP4:
                    skip = grouped_gemv_mxfp4_vtcm_bytes(
                        hidden, E, FFN_GEMV_ARM_MAX_ROWS
                    )
                else:
                    skip = grouped_gemv_mxfp6_vtcm_bytes(
                        hidden, E, FFN_GEMV_ARM_MAX_ROWS
                    )
                _shared_act_phase(
                    region[Float16](arena, s.sh_act),
                    sh_gate,
                    sh_up,
                    rows,
                    shared_dim,
                    shared_stride,
                    min(num_cores, Int(npu_num_cores())) - 1,
                    NUM_COMPUTE_THREADS - 1,
                    skip,
                )
            # The grouped GEMV stores `gate_up` from HVX straight to DDR and the
            # down/combine arm DMAs it on other cores; the barrier fences only
            # its last arriver, so every thread drains its own stores first.
            _syncht()
            glm53_stamp(ST_QE_GUP)
            global_barrier[num_cores]()
            glm53_stamp(ST_QE_BAR_GUP)
            _gemv_arm_down_combine[
                num_cores, TOP_K, 1.0, act, w_e == FFN_W_MXFP4
            ](
                routed,
                gate_up,
                w_down,
                expert_start,
                expert_ids,
                restore,
                router_weight,
                E,
                hidden,
                moe_dim,
                total,
                rows,
            )
            # The arm stores each token's combined `routed` columns from HVX
            # straight to DDR; the shared-expert phase DMAs them on other cores.
            _syncht()
            glm53_stamp(ST_QE_DOWN)
            global_barrier[num_cores]()
            glm53_stamp(ST_QE_BAR_DOWN)
            comptime if shared_mxfp6:
                var sh_act = region[Float16](arena, s.sh_act)
                var sh_down = region[Float16](arena, s.sh_down)
                comptime if shared_mx8:
                    _gemv_mxfp8_rows[num_cores, max_rows](
                        sh_down, sh_act, w_sh_down, rows, shared_dim, hidden
                    )
                else:
                    _gemv_mxfp6_rows[num_cores, max_rows](
                        sh_down, sh_act, w_sh_down, rows, shared_dim, hidden
                    )
                global_barrier[num_cores]()
                _shared_epilogue_phase[num_cores](
                    output, routed, sh_down, sh_scale, rows, hidden
                )
            else:
                _shared_down_phase[num_cores](
                    output,
                    routed,
                    sh_gate,
                    sh_up,
                    sh_scale,
                    w_sh_down.unsafe_bitcast[Float16](),
                    rows,
                    hidden,
                    shared_dim,
                )
            glm53_stamp(ST_QE_SHARED)

    comptime if split_ar:
        qwen4_exp_allreduce_begin[num_cores, stamp_base=ST_QE_AR, emu_b=True](
            output_all, rows_all * hidden * 2, n_ranks, data, tcm, signals
        )
    else:
        qwen4_exp_allreduce_phase[num_cores, stamp_base=ST_QE_AR, emu_b=True](
            output_all, rows_all * hidden * 2, n_ranks, data, tcm, signals
        )

    comptime if own_trace:
        glm53_stamp_close()


@inline(.never)
def qwen4_exp_moe_layer_kernel[
    num_cores: Int, TOP_K: Int, w_e: Int = FFN_W_MXFP6
](
    output: F16Ptr,
    router_idx: I32Ptr,
    arena: U8Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    w_sh_gate: F16Ptr,
    w_sh_up: F16Ptr,
    w_sh_down: F16Ptr,
    w_sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Device entry point; see the module docstring. `w_sh_gate_up` is
    `moe_impl=1`'s operand -- unused here (this op's shared expert is fp16,
    `moe_impl=0` only), carried for the one global `_NPTR`/`_launch`."""
    moe_half_body[num_cores, TOP_K, own_trace=True, w_e=w_e](
        output,
        router_idx,
        arena,
        x,
        router_w,
        w_sh_gate.unsafe_bitcast[UInt8](),
        w_sh_up.unsafe_bitcast[UInt8](),
        w_sh_down.unsafe_bitcast[UInt8](),
        w_sh_scale,
        w_gate_up,
        w_down,
        w_sh_gate_up,
        rows,
        hidden,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        data,
        tcm,
        signals,
    )


@inline(.never)
def qwen4_exp_moe_layer_kernel_packed[
    num_cores: Int,
    TOP_K: Int,
    w_e: Int = FFN_W_MXFP6,
](
    output: F16Ptr,
    router_idx: I32Ptr,
    arena: U8Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    w_sh_gate: F16Ptr,
    w_sh_up: F16Ptr,
    w_sh_down: F16Ptr,
    w_sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Packed-launch entry: `fix` rebases the pointer arguments."""
    var raw = StaticTuple[Int, 12](
        Int(output),
        Int(router_idx),
        Int(arena),
        Int(x),
        Int(router_w),
        Int(w_sh_gate),
        Int(w_sh_up),
        Int(w_sh_down),
        Int(w_sh_scale),
        Int(w_gate_up),
        Int(w_down),
        Int(w_sh_gate_up),
    )
    qwen4_exp_moe_layer_kernel[num_cores, TOP_K, w_e](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Int32](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[Float16](raw, fix, 4),
        layer_ptr[Float16](raw, fix, 5),
        layer_ptr[Float16](raw, fix, 6),
        layer_ptr[Float16](raw, fix, 7),
        layer_ptr[Float16](raw, fix, 8),
        layer_ptr[UInt8](raw, fix, 9),
        layer_ptr[UInt8](raw, fix, 10),
        layer_ptr[UInt8](raw, fix, 11),
        rows,
        hidden,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        data,
        tcm,
        signals,
    )


@inline(.never)
def qwen4_exp_moe_layer_shared_mxfp6_kernel[
    num_cores: Int,
    TOP_K: Int,
    moe_impl: Int = 1,
    qe_tables_resident: Bool = True,
    w_e: Int = FFN_W_MXFP6,
    shared_mx8: Bool = False,
    router_prefetched: Bool = False,
    shared_resident: Bool = False,
](
    output: F16Ptr,
    router_idx: I32Ptr,
    arena: U8Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    w_sh_gate: U8Ptr,
    w_sh_up: U8Ptr,
    w_sh_down: U8Ptr,
    w_sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Device entry point with the shared expert's MXFP6 grids."""
    comptime if router_prefetched or shared_resident:
        var router_handle: UInt32 = 0
        var shared_handles = SharedHandles(fill=0)
        comptime if router_prefetched:
            router_handle = moe_router_prefetch_begin[num_cores](
                router_w, E, hidden
            )
        comptime if shared_resident:
            shared_handles = moe_shared_prefetch_begin[FFN_W_MXFP8, num_cores](
                w_sh_gate, w_sh_down, hidden, shared_dim
            )
        comptime if router_prefetched:
            moe_router_prefetch_wait[num_cores](router_handle, E)
        comptime if shared_resident:
            moe_shared_prefetch_wait[FFN_W_MXFP8, num_cores](
                shared_handles, hidden, shared_dim
            )
        global_barrier[num_cores]()
    moe_half_body[
        num_cores,
        TOP_K,
        True,
        own_trace=True,
        moe_impl=moe_impl,
        qe_tables_resident=qe_tables_resident,
        qe_x_routed=qe_tables_resident,
        w_e=w_e,
        shared_mx8=shared_mx8,
        router_prefetched=router_prefetched,
        shared_resident=shared_resident,
    ](
        output,
        router_idx,
        arena,
        x,
        router_w,
        w_sh_gate,
        w_sh_up,
        w_sh_down,
        w_sh_scale,
        w_gate_up,
        w_down,
        w_sh_gate_up,
        rows,
        hidden,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        data,
        tcm,
        signals,
    )


@inline(.never)
def qwen4_exp_moe_layer_shared_mxfp6_kernel_packed[
    num_cores: Int,
    TOP_K: Int,
    moe_impl: Int = 1,
    qe_tables_resident: Bool = True,
    w_e: Int = FFN_W_MXFP6,
    shared_mx8: Bool = False,
    router_prefetched: Bool = False,
    shared_resident: Bool = False,
](
    output: F16Ptr,
    router_idx: I32Ptr,
    arena: U8Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    w_sh_gate: U8Ptr,
    w_sh_up: U8Ptr,
    w_sh_down: U8Ptr,
    w_sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Packed-launch entry: `fix` rebases the pointer arguments."""
    var raw = StaticTuple[Int, 12](
        Int(output),
        Int(router_idx),
        Int(arena),
        Int(x),
        Int(router_w),
        Int(w_sh_gate),
        Int(w_sh_up),
        Int(w_sh_down),
        Int(w_sh_scale),
        Int(w_gate_up),
        Int(w_down),
        Int(w_sh_gate_up),
    )
    qwen4_exp_moe_layer_shared_mxfp6_kernel[
        num_cores,
        TOP_K,
        moe_impl,
        qe_tables_resident,
        w_e,
        shared_mx8,
        router_prefetched,
        shared_resident,
    ](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Int32](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[Float16](raw, fix, 4),
        layer_ptr[UInt8](raw, fix, 5),
        layer_ptr[UInt8](raw, fix, 6),
        layer_ptr[UInt8](raw, fix, 7),
        layer_ptr[Float16](raw, fix, 8),
        layer_ptr[UInt8](raw, fix, 9),
        layer_ptr[UInt8](raw, fix, 10),
        layer_ptr[UInt8](raw, fix, 11),
        rows,
        hidden,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        data,
        tcm,
        signals,
    )


@inline(.never)
def qwen4_exp_moe_layer_shared_mxfp6_router_kernel[
    num_cores: Int, TOP_K: Int, w_e: Int = FFN_W_MXFP6
](
    output: F16Ptr,
    router_idx: I32Ptr,
    arena: U8Ptr,
    x: F16Ptr,
    router_w: U8Ptr,
    w_sh_gate: U8Ptr,
    w_sh_up: U8Ptr,
    w_sh_down: U8Ptr,
    w_sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Device entry point with the MXFP6 router grid and shared expert."""
    moe_half_body[num_cores, TOP_K, True, True, own_trace=True, w_e=w_e](
        output,
        router_idx,
        arena,
        x,
        router_w.unsafe_bitcast[Float16](),
        w_sh_gate,
        w_sh_up,
        w_sh_down,
        w_sh_scale,
        w_gate_up,
        w_down,
        w_sh_gate_up,
        rows,
        hidden,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        data,
        tcm,
        signals,
    )


@inline(.never)
def qwen4_exp_moe_layer_shared_mxfp6_router_kernel_packed[
    num_cores: Int,
    TOP_K: Int,
    w_e: Int = FFN_W_MXFP6,
](
    output: F16Ptr,
    router_idx: I32Ptr,
    arena: U8Ptr,
    x: F16Ptr,
    router_w: U8Ptr,
    w_sh_gate: U8Ptr,
    w_sh_up: U8Ptr,
    w_sh_down: U8Ptr,
    w_sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    w_sh_gate_up: U8Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    n_ranks: Int,
    fix: U32Ptr,
    data: U8Ptr,
    tcm: U8Ptr,
    signals: U32Ptr,
):
    """Packed-launch entry: `fix` rebases the pointer arguments."""
    var raw = StaticTuple[Int, 12](
        Int(output),
        Int(router_idx),
        Int(arena),
        Int(x),
        Int(router_w),
        Int(w_sh_gate),
        Int(w_sh_up),
        Int(w_sh_down),
        Int(w_sh_scale),
        Int(w_gate_up),
        Int(w_down),
        Int(w_sh_gate_up),
    )
    qwen4_exp_moe_layer_shared_mxfp6_router_kernel[num_cores, TOP_K, w_e](
        layer_ptr[Float16](raw, fix, 0),
        layer_ptr[Int32](raw, fix, 1),
        layer_ptr[UInt8](raw, fix, 2),
        layer_ptr[Float16](raw, fix, 3),
        layer_ptr[UInt8](raw, fix, 4),
        layer_ptr[UInt8](raw, fix, 5),
        layer_ptr[UInt8](raw, fix, 6),
        layer_ptr[UInt8](raw, fix, 7),
        layer_ptr[Float16](raw, fix, 8),
        layer_ptr[UInt8](raw, fix, 9),
        layer_ptr[UInt8](raw, fix, 10),
        layer_ptr[UInt8](raw, fix, 11),
        rows,
        hidden,
        E,
        moe_dim,
        shared_dim,
        n_ranks,
        data,
        tcm,
        signals,
    )


def check_moe_half[
    name: StaticString,
    TOP_K: Int,
    shared_mxfp6: Bool = False,
    router_mxfp6: Bool = False,
    shared_prefetched: Bool = False,
    shared_mx8: Bool = False,
    w_e: Int = FFN_W_MXFP6,
    router_prefetched: Bool = False,
    shared_resident: Bool = False,
](
    rows: Int,
    hidden: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    router_rows: Int,
    router_cols: Int,
    gate_shape: Tuple[Int, Int],
    up_shape: Tuple[Int, Int],
    down_shape: Tuple[Int, Int],
    scale_shape: Tuple[Int, Int],
    gate_up_bytes: Int,
    down_bytes: Int,
    gate_up_experts: Int,
    down_experts: Int,
    num_ranks: Int,
) raises:
    """Raises unless the operands fit the launch: the row cap, the GEMV
    arm's bounds, the operand shapes and the collective's payload."""
    if rows < 1 or rows > QWEN4_EXP_MOE_MAX_ROWS:
        raise Error(
            name,
            ": ",
            rows,
            " rows; one launch takes 1 to ",
            QWEN4_EXP_MOE_MAX_ROWS,
        )
    var pass_rows = min(rows, qwen4_exp_moe_max_rows[TOP_K])
    if not ffn_gemv_arm_applies(
        _LAYER_CORES, E, pass_rows * TOP_K, hidden, moe_dim
    ):
        raise Error(name, ": the routed experts do not fit the GEMV arm")
    if hidden % _VEC_W != 0 or hidden % _COL_GROUP != 0:
        raise Error(name, ": hidden must be a multiple of ", _VEC_W)
    # A one-pass phase 1 deals every shared and active-expert tile at once.
    var p1_units = ceildiv(
        2 * align_up(shared_dim, _TILE_ROWS), _TILE_ROWS
    ) + min(E, rows * TOP_K) * ceildiv(
        2 * align_up(moe_dim, _TILE_ROWS), _TILE_ROWS
    )
    if (
        ceildiv(p1_units, _LAYER_CORES * NUM_COMPUTE_THREADS) + 1
        > _MAX_TILES_PER_WORKER
    ):
        raise Error(name, ": phase 1 deals a worker more tiles than it holds")
    if hidden * 2 > 65535 or E * 2 > 65535:
        raise Error(name, ": a row exceeds one DMA descriptor")
    if E > _QE_TABLES_MAX_EXPERTS:
        raise Error(
            name,
            ": ",
            E,
            " experts; the VTCM routing tables hold ",
            _QE_TABLES_MAX_EXPERTS,
        )
    comptime if shared_prefetched:
        if shared_dim * hidden * 2 > _SHARED_PREFETCH_BYTES:
            raise Error(
                name,
                ": the shared-expert VTCM prefetch reservation (",
                _SHARED_PREFETCH_BYTES,
                " B per matrix) is too small for shared_dim=",
                shared_dim,
                " hidden=",
                hidden,
            )
    comptime if shared_resident:
        if not moe_shared_prefetch_fits[FFN_W_MXFP8, _LAYER_CORES](
            hidden, shared_dim
        ):
            raise Error(
                name,
                (
                    ": the shared expert does not fit the resident VTCM layout"
                    " (its gate|up slots and down runs in 2 MiB)"
                ),
            )
    comptime if router_prefetched:
        if not moe_router_prefetch_fits[_LAYER_CORES](E, hidden):
            raise Error(
                name,
                ": the router slice (",
                ceildiv(E, _LAYER_CORES) * hidden * 2,
                " B per core) does not fit ROUTER_SLOT (",
                ROUTER_SLOT_BYTES,
                " B)",
            )
    comptime if router_mxfp6:
        # `E` is a whole number of tile rows (the scores keep `[rows, E]`).
        var router_grid = (
            ceildiv(E, _TILE_ROWS),
            ceildiv(hidden, _CHUNK_K) * Int(MXFP6_NUM_BYTES_PER_CHUNK) // 2,
        )
        if (
            E % _TILE_ROWS != 0
            or router_rows != router_grid[0]
            or router_cols != router_grid[1]
        ):
            raise Error(
                name,
                ": gate_weight must be the MXFP6 grid [",
                router_grid[0],
                ", ",
                router_grid[1],
                "] of [E, hidden] with E a multiple of ",
                _TILE_ROWS,
            )
    else:
        if router_rows != E or router_cols != hidden:
            raise Error(name, ": gate_weight must be [E, hidden]")
    comptime if shared_mx8:
        check_mx8_grid(
            name,
            "shared gate_proj (gate grid then up grid)",
            gate_shape[0],
            gate_shape[1],
            2 * ceildiv(shared_dim, _TILE_ROWS) * _TILE_ROWS,
            hidden,
        )
        check_mx8_grid(
            name,
            "shared down_proj",
            down_shape[0],
            down_shape[1],
            hidden,
            shared_dim,
        )
        if shared_dim < 1 or shared_dim * 2 > 65535:
            raise Error(name, ": shared_dim out of range")
    elif shared_mxfp6:
        # The grids' shapes: `ceildiv(N, 32)` row tiles of `ceildiv(K, 128)`
        # chunks (3200 bytes = 1600 uint16 each).
        var gate_grid = (
            ceildiv(shared_dim, _TILE_ROWS),
            ceildiv(hidden, _CHUNK_K) * Int(MXFP6_NUM_BYTES_PER_CHUNK) // 2,
        )
        var down_grid = (
            ceildiv(hidden, _TILE_ROWS),
            ceildiv(shared_dim, _CHUNK_K) * Int(MXFP6_NUM_BYTES_PER_CHUNK) // 2,
        )
        if (
            gate_shape[0] != gate_grid[0]
            or gate_shape[1] != gate_grid[1]
            or up_shape[0] != gate_grid[0]
            or up_shape[1] != gate_grid[1]
        ):
            raise Error(
                name,
                ": shared gate_proj and up_proj must be the MXFP6 grid [",
                gate_grid[0],
                ", ",
                gate_grid[1],
                "] of [S, hidden]",
            )
        if down_shape[0] != down_grid[0] or down_shape[1] != down_grid[1]:
            raise Error(
                name,
                ": shared down_proj must be the MXFP6 grid [",
                down_grid[0],
                ", ",
                down_grid[1],
                "] of [hidden, S]",
            )
        if shared_dim < 1 or shared_dim * 2 > 65535:
            raise Error(name, ": shared_dim out of range")
    else:
        if (
            gate_shape[0] != shared_dim
            or gate_shape[1] != hidden
            or up_shape[0] != shared_dim
            or up_shape[1] != hidden
        ):
            raise Error(
                name, ": shared gate_proj and up_proj must be [S, hidden]"
            )
        if down_shape[0] != hidden or down_shape[1] != shared_dim:
            raise Error(name, ": shared down_proj must be [hidden, S]")
    if scale_shape[0] != 1 or scale_shape[1] != hidden:
        raise Error(name, ": shared_expert_gate must be [1, hidden]")
    if gate_up_experts != E or down_experts != E:
        raise Error(name, ": every expert stack must hold E experts")
    var k_chunks = ceildiv(hidden, _CHUNK_K)
    var leg = align_up(moe_dim, _TILE_ROWS)
    if (
        gate_up_bytes
        != E * ceildiv(2 * leg, _TILE_ROWS) * k_chunks * _w_chunk_bytes[w_e]
    ):
        raise Error(name, ": the experts' gate|up grid size is off")
    if (
        down_bytes
        != E
        * ceildiv(hidden, _TILE_ROWS)
        * ceildiv(moe_dim, _CHUNK_K)
        * _w_chunk_bytes[w_e]
    ):
        raise Error(name, ": the experts' down grid size is off")
    # The one-rank launch (no qshmem regions) hangs on Dragonfly; one device
    # runs the separate ops instead (`qwen4_exp.py::_FUSED_MOE_LAYER`).
    if num_ranks < 2:
        raise Error(name, ": needs at least two ranks, got ", num_ranks)
    _ar_require_pow2[name](num_ranks)
    if rows * hidden > QSHMEM_ALLREDUCE_MAX_ELEMS:
        raise Error(name, ": the collective payload exceeds one slot")


def _launch[
    TOP_K: Int,
    shared_mxfp6: Bool = False,
    router_mxfp6: Bool = False,
    moe_impl: Int = 0,
    w_e: Int = FFN_W_MXFP6,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR],
    rows: Int,
    hidden: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    rank: Int,
    n_ranks: Int,
) raises:
    """Allocates the arena (sized for the row cap, so every decode step asks
    the driver's pool for the same bytes), fills its pointer slot and
    launches."""
    var arena = ctx.enqueue_create_buffer[DType.uint8](
        MoeLayerScratch(
            qwen4_exp_moe_max_rows[TOP_K],
            TOP_K,
            hidden,
            E,
            moe_dim,
            shared_dim,
            shared_mxfp6,
            moe_impl == 1,
        ).total
        # The stamps' slot region, past the scratch the kernel uses
        # (`moe_half_body` finds it at `arena + MoeLayerScratch.total`).
        + (GLM53_TRACE_BYTES if DRAGONFLY_LAYER_STAMP else 0)
    )
    var all_ptrs = ptrs
    all_ptrs[2] = (
        arena.unsafe_ptr().as_unsafe_any_origin().unsafe_bitcast[NoneType]()
    )
    var ints = StaticTuple[Int, _NINT](
        rows, hidden, E, moe_dim, shared_dim, n_ranks
    )
    comptime if router_mxfp6:
        comptime kernel = qwen4_exp_moe_layer_shared_mxfp6_router_kernel[
            _LAYER_CORES, TOP_K, w_e
        ]
        comptime kernel_p = qwen4_exp_moe_layer_shared_mxfp6_router_kernel_packed[
            _LAYER_CORES, TOP_K, w_e
        ]
        comptime if QWEN4_EXP_PACK_LAYERS:
            enqueue_layer[kernel_p, packed=True](
                ctx, all_ptrs, ints, UInt32(rank), UInt32(n_ranks)
            )
        else:
            enqueue_layer[kernel](
                ctx, all_ptrs, ints, UInt32(rank), UInt32(n_ranks)
            )
    elif shared_mxfp6:
        comptime kernel = qwen4_exp_moe_layer_shared_mxfp6_kernel[
            _LAYER_CORES, TOP_K, moe_impl, w_e=w_e
        ]
        comptime kernel_p = qwen4_exp_moe_layer_shared_mxfp6_kernel_packed[
            _LAYER_CORES, TOP_K, moe_impl, w_e=w_e
        ]
        comptime if QWEN4_EXP_PACK_LAYERS:
            enqueue_layer[kernel_p, packed=True](
                ctx, all_ptrs, ints, UInt32(rank), UInt32(n_ranks)
            )
        else:
            enqueue_layer[kernel](
                ctx, all_ptrs, ints, UInt32(rank), UInt32(n_ranks)
            )
    else:
        comptime kernel = qwen4_exp_moe_layer_kernel[_LAYER_CORES, TOP_K, w_e]
        comptime kernel_p = qwen4_exp_moe_layer_kernel_packed[
            _LAYER_CORES, TOP_K, w_e
        ]
        comptime if QWEN4_EXP_PACK_LAYERS:
            enqueue_layer[kernel_p, packed=True](
                ctx, all_ptrs, ints, UInt32(rank), UInt32(n_ranks)
            )
        else:
            enqueue_layer[kernel](
                ctx, all_ptrs, ints, UInt32(rank), UInt32(n_ranks)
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
def _po(t: Some[Tensor]) -> Pointer[NoneType, MutUnsafeAnyOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    return (
        t.to_tile_tensor[type_of(t).dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_bitcast[NoneType]()
    )


@extensibility.register("moe.qwen4_exp_moe_layer", DRAGONFLY)
struct Qwen4ExpMoeLayer:
    """One device's qwen4_exp MoE block for a decode step, allreduced; see
    the module docstring.

    Outputs: `output [T, hidden]` fp16, the block's output summed over the
    ranks, and `router_idx [T, top_k]` int32, the selected experts in
    descending logit order. Values: `x [T, hidden]` fp16; the router's
    `gate_weight [E, hidden]` fp16; this rank's shared-expert slice,
    `gate_proj` and `up_proj` `[S, hidden]`, `down_proj [hidden, S]`, and the
    replicated `shared_expert_gate [1, hidden]`, all fp16; this rank's
    MXFP6 expert grids, `experts_gate_up` and `experts_down`
    (`moe.ffn.mega.combine.mxfp6`'s operands). Parameters: `top_k`,
    `moe_dim` (this rank's intermediate width of each expert), `rank_id` and
    `num_ranks` of the collective (at least two).
    """

    @staticmethod
    def execute[
        top_k: Int,
        moe_dim: Int,
        rank_id: Int = 0,
        num_ranks: Int = 2,
        expert_format: Int = FFN_W_MXFP6,
        experts_dtype: DType = (
            DType.uint8 if expert_format == FFN_W_MXFP4 else DType.uint16
        ),
    ](
        output: Some[Output & Tensor],
        router_idx: Some[Output & Tensor],
        x: Some[Input & Tensor],
        gate_weight: Some[Input & Tensor],
        shared_gate_proj: Some[Input & Tensor],
        shared_up_proj: Some[Input & Tensor],
        shared_down_proj: Some[Input & Tensor],
        shared_expert_gate: Some[Input & Tensor],
        experts_gate_up: Some[Input & Tensor],
        experts_down: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "moe.qwen4_exp_moe_layer"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(router_idx), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(gate_weight), TileTensorable)
        comptime assert conforms_to(type_of(shared_gate_proj), TileTensorable)
        comptime assert conforms_to(type_of(shared_up_proj), TileTensorable)
        comptime assert conforms_to(type_of(shared_down_proj), TileTensorable)
        comptime assert conforms_to(type_of(shared_expert_gate), TileTensorable)
        comptime assert conforms_to(type_of(experts_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(experts_down), TileTensorable)
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(output).rank == 2
        comptime assert type_of(router_idx).dtype == DType.int32
        comptime assert type_of(router_idx).rank == 2
        comptime assert type_of(x).dtype == DType.float16
        comptime assert type_of(x).rank == 2
        comptime assert type_of(gate_weight).dtype == DType.float16
        comptime assert type_of(gate_weight).rank == 2
        comptime assert type_of(shared_gate_proj).dtype == DType.float16
        comptime assert type_of(shared_gate_proj).rank == 2
        comptime assert type_of(shared_up_proj).dtype == DType.float16
        comptime assert type_of(shared_up_proj).rank == 2
        comptime assert type_of(shared_down_proj).dtype == DType.float16
        comptime assert type_of(shared_down_proj).rank == 2
        comptime assert type_of(shared_expert_gate).dtype == DType.float16
        comptime assert type_of(shared_expert_gate).rank == 2
        comptime assert type_of(experts_gate_up).dtype == experts_dtype
        comptime assert type_of(experts_gate_up).rank == 3
        comptime assert type_of(experts_down).dtype == experts_dtype
        comptime assert type_of(experts_down).rank == 3
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            top_k > 0 and moe_dim > 0
        ), "moe.qwen4_exp_moe_layer: top_k and moe_dim must be positive"
        var rows = Int(x.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if rows == 0:
            return
        var hidden = Int(x.shape()[1].value())
        var E = Int(gate_weight.shape()[0].value())
        var shared_dim = Int(shared_gate_proj.shape()[0].value())
        if (
            Int(output.shape()[0].value()) != rows
            or Int(output.shape()[1].value()) != hidden
        ):
            raise Error(name, ": output must be [T, hidden]")
        if (
            Int(router_idx.shape()[0].value()) != rows
            or Int(router_idx.shape()[1].value()) != top_k
        ):
            raise Error(name, ": router_idx must be [T, top_k]")
        check_moe_half[name, top_k, w_e=expert_format](
            rows,
            hidden,
            E,
            moe_dim,
            shared_dim,
            Int(gate_weight.shape()[0].value()),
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
            * size_of[Scalar[experts_dtype]](),
            Int(experts_down.shape()[0].value())
            * Int(experts_down.shape()[1].value())
            * Int(experts_down.shape()[2].value())
            * size_of[Scalar[experts_dtype]](),
            Int(experts_gate_up.shape()[0].value()),
            Int(experts_down.shape()[0].value()),
            num_ranks,
        )
        _launch[top_k, w_e=expert_format](
            ctx,
            StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR](
                _po(output),
                _po(router_idx),
                _p(x),
                _p(x),
                _p(gate_weight),
                _p(shared_gate_proj),
                _p(shared_up_proj),
                _p(shared_down_proj),
                _p(shared_expert_gate),
                _p(experts_gate_up),
                _p(experts_down),
                # `moe_impl=1`'s operand; this op is fp16-shared (moe_impl=0
                # always), so this slot is never read -- a duplicate of an
                # already-passed pointer, for the one global `_NPTR`.
                _p(shared_gate_proj),
            ),
            rows,
            hidden,
            E,
            moe_dim,
            shared_dim,
            rank_id,
            num_ranks,
        )


@extensibility.register("moe.qwen4_exp_moe_layer_shared_mxfp6", DRAGONFLY)
struct Qwen4ExpMoeLayerSharedMxfp6:
    """`moe.qwen4_exp_moe_layer` with the shared expert's projections as MXFP6
    grids (`uint16`, `matmul.mxfp6`'s operand): `shared_gate_proj` and
    `shared_up_proj` `[ceildiv(S, 32), ceildiv(hidden, 128) * 1600]`."""

    @staticmethod
    def execute[
        top_k: Int,
        moe_dim: Int,
        shared_dim: Int,
        rank_id: Int = 0,
        num_ranks: Int = 2,
        moe_impl: Int = 1,
        expert_format: Int = FFN_W_MXFP6,
        experts_dtype: DType = (
            DType.uint8 if expert_format == FFN_W_MXFP4 else DType.uint16
        ),
    ](
        output: Some[Output & Tensor],
        router_idx: Some[Output & Tensor],
        x: Some[Input & Tensor],
        gate_weight: Some[Input & Tensor],
        shared_gate_proj: Some[Input & Tensor],
        shared_up_proj: Some[Input & Tensor],
        shared_down_proj: Some[Input & Tensor],
        shared_expert_gate: Some[Input & Tensor],
        experts_gate_up: Some[Input & Tensor],
        experts_down: Some[Input & Tensor],
        shared_gate_up_proj: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "moe.qwen4_exp_moe_layer_shared_mxfp6"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(router_idx), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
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
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(output).rank == 2
        comptime assert type_of(router_idx).dtype == DType.int32
        comptime assert type_of(router_idx).rank == 2
        comptime assert type_of(x).dtype == DType.float16
        comptime assert type_of(x).rank == 2
        comptime assert type_of(gate_weight).dtype == DType.float16
        comptime assert type_of(gate_weight).rank == 2
        comptime assert type_of(shared_gate_proj).dtype == DType.uint16
        comptime assert type_of(shared_gate_proj).rank == 2
        comptime assert type_of(shared_up_proj).dtype == DType.uint16
        comptime assert type_of(shared_up_proj).rank == 2
        comptime assert type_of(shared_down_proj).dtype == DType.uint16
        comptime assert type_of(shared_down_proj).rank == 2
        comptime assert type_of(shared_expert_gate).dtype == DType.float16
        comptime assert type_of(shared_expert_gate).rank == 2
        comptime assert type_of(experts_gate_up).dtype == experts_dtype
        comptime assert type_of(experts_gate_up).rank == 3
        comptime assert type_of(experts_down).dtype == experts_dtype
        comptime assert type_of(experts_down).rank == 3
        comptime assert type_of(shared_gate_up_proj).dtype == DType.uint16
        comptime assert type_of(shared_gate_up_proj).rank == 2
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert top_k > 0 and moe_dim > 0 and shared_dim > 0, (
            "moe.qwen4_exp_moe_layer_shared_mxfp6: top_k, moe_dim and"
            " shared_dim must be positive"
        )
        var rows = Int(x.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if rows == 0:
            return
        var hidden = Int(x.shape()[1].value())
        var E = Int(gate_weight.shape()[0].value())
        if (
            Int(output.shape()[0].value()) != rows
            or Int(output.shape()[1].value()) != hidden
        ):
            raise Error(name, ": output must be [T, hidden]")
        if (
            Int(router_idx.shape()[0].value()) != rows
            or Int(router_idx.shape()[1].value()) != top_k
        ):
            raise Error(name, ": router_idx must be [T, top_k]")
        check_moe_half[name, top_k, True, w_e=expert_format](
            rows,
            hidden,
            E,
            moe_dim,
            shared_dim,
            Int(gate_weight.shape()[0].value()),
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
            * size_of[Scalar[experts_dtype]](),
            Int(experts_down.shape()[0].value())
            * Int(experts_down.shape()[1].value())
            * Int(experts_down.shape()[2].value())
            * size_of[Scalar[experts_dtype]](),
            Int(experts_gate_up.shape()[0].value()),
            Int(experts_down.shape()[0].value()),
            num_ranks,
        )
        comptime if moe_impl == 1:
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
        _launch[top_k, True, False, moe_impl, expert_format](
            ctx,
            StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR](
                _po(output),
                _po(router_idx),
                _p(x),
                _p(x),
                _p(gate_weight),
                _p(shared_gate_proj),
                _p(shared_up_proj),
                _p(shared_down_proj),
                _p(shared_expert_gate),
                _p(experts_gate_up),
                _p(experts_down),
                _p(shared_gate_up_proj),
            ),
            rows,
            hidden,
            E,
            moe_dim,
            shared_dim,
            rank_id,
            num_ranks,
        )


@extensibility.register(
    "moe.qwen4_exp_moe_layer_shared_mxfp6_router", DRAGONFLY
)
struct Qwen4ExpMoeLayerSharedMxfp6Router:
    """`moe.qwen4_exp_moe_layer_shared_mxfp6` with the router's `gate_weight` an
    MXFP6 grid too (`uint16`, `[E / 32, ceildiv(hidden, 128) * 1600]`; `E`
    comes from the expert stacks' leading dim and must be a multiple of 32)."""

    @staticmethod
    def execute[
        top_k: Int,
        moe_dim: Int,
        shared_dim: Int,
        rank_id: Int = 0,
        num_ranks: Int = 2,
        expert_format: Int = FFN_W_MXFP6,
        experts_dtype: DType = (
            DType.uint8 if expert_format == FFN_W_MXFP4 else DType.uint16
        ),
    ](
        output: Some[Output & Tensor],
        router_idx: Some[Output & Tensor],
        x: Some[Input & Tensor],
        gate_weight: Some[Input & Tensor],
        shared_gate_proj: Some[Input & Tensor],
        shared_up_proj: Some[Input & Tensor],
        shared_down_proj: Some[Input & Tensor],
        shared_expert_gate: Some[Input & Tensor],
        experts_gate_up: Some[Input & Tensor],
        experts_down: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "moe.qwen4_exp_moe_layer_shared_mxfp6_router"
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(router_idx), TileTensorable)
        comptime assert conforms_to(type_of(x), TileTensorable)
        comptime assert conforms_to(type_of(gate_weight), TileTensorable)
        comptime assert conforms_to(type_of(shared_gate_proj), TileTensorable)
        comptime assert conforms_to(type_of(shared_up_proj), TileTensorable)
        comptime assert conforms_to(type_of(shared_down_proj), TileTensorable)
        comptime assert conforms_to(type_of(shared_expert_gate), TileTensorable)
        comptime assert conforms_to(type_of(experts_gate_up), TileTensorable)
        comptime assert conforms_to(type_of(experts_down), TileTensorable)
        comptime assert type_of(output).dtype == DType.float16
        comptime assert type_of(output).rank == 2
        comptime assert type_of(router_idx).dtype == DType.int32
        comptime assert type_of(router_idx).rank == 2
        comptime assert type_of(x).dtype == DType.float16
        comptime assert type_of(x).rank == 2
        comptime assert type_of(gate_weight).dtype == DType.uint16
        comptime assert type_of(gate_weight).rank == 2
        comptime assert type_of(shared_gate_proj).dtype == DType.uint16
        comptime assert type_of(shared_gate_proj).rank == 2
        comptime assert type_of(shared_up_proj).dtype == DType.uint16
        comptime assert type_of(shared_up_proj).rank == 2
        comptime assert type_of(shared_down_proj).dtype == DType.uint16
        comptime assert type_of(shared_down_proj).rank == 2
        comptime assert type_of(shared_expert_gate).dtype == DType.float16
        comptime assert type_of(shared_expert_gate).rank == 2
        comptime assert type_of(experts_gate_up).dtype == experts_dtype
        comptime assert type_of(experts_gate_up).rank == 3
        comptime assert type_of(experts_down).dtype == experts_dtype
        comptime assert type_of(experts_down).rank == 3
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name,
                ": unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert top_k > 0 and moe_dim > 0 and shared_dim > 0, (
            "moe.qwen4_exp_moe_layer_shared_mxfp6: top_k, moe_dim and"
            " shared_dim must be positive"
        )
        var rows = Int(x.shape()[0].value())
        # Zero rows (idle data-parallel replica): nothing to write.
        if rows == 0:
            return
        var hidden = Int(x.shape()[1].value())
        var E = Int(experts_gate_up.shape()[0].value())
        if (
            Int(output.shape()[0].value()) != rows
            or Int(output.shape()[1].value()) != hidden
        ):
            raise Error(name, ": output must be [T, hidden]")
        if (
            Int(router_idx.shape()[0].value()) != rows
            or Int(router_idx.shape()[1].value()) != top_k
        ):
            raise Error(name, ": router_idx must be [T, top_k]")
        check_moe_half[name, top_k, True, True, w_e=expert_format](
            rows,
            hidden,
            E,
            moe_dim,
            shared_dim,
            Int(gate_weight.shape()[0].value()),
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
            * size_of[Scalar[experts_dtype]](),
            Int(experts_down.shape()[0].value())
            * Int(experts_down.shape()[1].value())
            * Int(experts_down.shape()[2].value())
            * size_of[Scalar[experts_dtype]](),
            Int(experts_gate_up.shape()[0].value()),
            Int(experts_down.shape()[0].value()),
            num_ranks,
        )
        _launch[top_k, True, True, w_e=expert_format](
            ctx,
            StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], _NPTR](
                _po(output),
                _po(router_idx),
                _p(x),
                _p(x),
                _p(gate_weight),
                _p(shared_gate_proj),
                _p(shared_up_proj),
                _p(shared_down_proj),
                _p(shared_expert_gate),
                _p(experts_gate_up),
                _p(experts_down),
                # `moe_impl=1` is not wired for this op in this pass (see the
                # kernel's docstring); unread duplicate for the global `_NPTR`.
                _p(shared_gate_proj),
            ),
            rows,
            hidden,
            E,
            moe_dim,
            shared_dim,
            rank_id,
            num_ranks,
        )
