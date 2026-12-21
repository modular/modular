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
"""Multi-token device body of one device's share of a qwen4_exp MoE block, for
prefill, before the decoder's allreduce (T6 stage 1."""

from std.math import align_up, ceildiv, exp, iota
from std.sys import simd_width_of
from std.sys.defines import get_defined_bool
from std.utils import StaticTuple

from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.hmx import (
    HMX_ALIGNMENT,
    HMXMatmulDims,
    hmx_crouton_dims_from_flat,
    hmx_crouton_matmul_16b,
    hmx_flat_dims_yd,
    hmx_matmul_bias_init_16b,
)
from qaic_max.qshim import qshim_udma_wait
from qaic_max.sync import (
    _syncht,
    sync_hvx_threads,
    sync_threads,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    hmx_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ..ffn_mega_moe.ffn_activation import ffn_silu, get_ffn_activation
from ..ffn_mega_moe.ffn_combine import ffn_combine_plan_dims
from ..ffn_mega_moe.ffn_io import (
    FFN_A_LOAD_GATHER_BATCH,
    FFN_A_LOAD_PERMUTED,
)
from ..ffn_mega_moe.ffn_mega import ffn_mega_kernel
from ..ffn_mega_moe.ffn_tile_config import ffn_select_tile
from ..ffn_mega_moe.ffn_vtcm import FFN_VTCM_BUDGET, FFNArena, FFNTileShape
from ..ffn_mega_moe.ffn_layer_gemv import (
    FFN_W_MXFP4,
    FFN_W_MXFP6,
    _w_chunk_bytes,
)
from ..gemma4_moe_route import _counting_sort
from ..gemv_mxfp6 import _CHUNK_K, _TILE_ROWS
from ..mxfp4 import MXFP4_NUM_BYTES_PER_CHUNK
from ..mxfp6 import MXFP6_NUM_BYTES_PER_CHUNK
from ..glm53.common import NUM_COMPUTE_THREADS, split_range
from ..glm53.layer_common import (
    F16Ptr,
    I32Ptr,
    U8Ptr,
    U32Ptr,
    Scratch,
    global_barrier,
    region,
)
from ..matmul.epilogue import EpilogueStore, plain_store
from ..matmul.matmul_hmx import get_matmul_params_generic
from ..matmul.matmul_smem_alloc import GENERIC_VTCM_SLACK, GENERIC_VTCM_TOTAL
from ..matmul.matmul_universal import DragonflyMatmulUniversal
from ..matmul.matmul_universal_impl import (
    CONVERT_REPLICATION,
    NUM_HVX,
    NUM_CROUTON_HVX,
    _croutonize_a_tile_generic,
    _decompress_mxfp6_b_tile_generic,
    _dma_a_tile_generic,
    _dma_b,
)
from ..tile.hmx_crouton import hmx_matmul_crouton_to_rm_16b
from ..topk import _topk_row
from ..utils import DRAGONFLY_NUM_CORES, fmac_sf_hf
from qaic_max.dma import DMAOps
from ..softmax.reduce import reduce_add
from .moe_layer import _softmax_top_k, _vtcm, _zero_f16
from .hc_site import mx8_grid_bytes

comptime _SUM_LANES: Int = 32
"""fp16 lanes per vector of the combine (`glm53/moe_prefill.mojo`'s)."""

comptime _VEC_W: Int = 64
"""fp16 lanes of one HVX vector."""

comptime MOE_TILE_M: Int = 128
"""Most rows of one expert in a work tile (`glm53/moe_prefill.mojo`'s, set in
1590e286009)."""

comptime _SHARED_TILE_M: Int = 64
"""Most rows of one shared-expert tile: with 1024 rows per chunk it gives
one tile per core."""

comptime _GATE_TILE_BYTES: Int = 192 * 1024
"""Most bytes of the epilogue's gate tile in the VTCM slack above the
matmul's budget (`GENERIC_VTCM_SLACK` is 256 KiB; the routing tables share it)."""

comptime QWEN4_EXP_MOE_PREFILL_PIPE: Bool = get_defined_bool[
    "QWEN4_EXP_MOE_PREFILL_PIPE", False
]()
"""`qwen_prefill_ffn_body` runs each core's routed work tiles as one stream of
weight tiles (`_qwen_routed_pipelined`, a port of GLM's M1 prefill MoE tile
prefetch, e70c1ce0210) instead of three `DragonflyMatmulUniversal` calls per tile."""

comptime _ROUTER_CHUNK_ROWS: Int = 256
"""Most rows one core routes between two transfers of its scores."""

comptime _ROW_GROUP: Int = 16
"""Rows in the unit the cores split rows by: a slice of `router_idx` (4 B *
`TOP_K` per row) and of `router_weight` (2 B * `TOP_K`) starts on a 64-byte
boundary for `TOP_K` = 10, so no two cores' transfers share a line."""

comptime _COUNT_LANES: Int = HVX_VECTOR_SIZE // 4
"""32-bit counters of one vector in the distributed sort's count table."""


def _sort_counts_stride(E: Int) -> Int:
    """32-bit counters per worker: the experts and their total, rounded up to
    whole vectors."""
    return align_up(E + 1, _COUNT_LANES)


def _sort_counts_bytes(E: Int) -> Int:
    """DDR bytes of every worker's count table (`glm53/moe_prefill.mojo`'s)."""
    return (
        DRAGONFLY_NUM_CORES * NUM_COMPUTE_THREADS * _sort_counts_stride(E) * 4
    )


comptime _GATHER_DEPTH: Int = 4
"""Row transfers a thread keeps in flight while it gathers expert-order rows."""

comptime PREFILL_ROWS: Int = 1024
"""Row granule of the prefill arenas, not a chunk size: the layer ops round
`tokens` up to a power-of-two class of it (`gdn_layer.mojo`,
`qsa_layer.mojo`, `ple_gate.mojo`)."""

# `MOE_PREFILL_ROWS` history. 1590e286009 chunked at 1024 rows.
comptime MOE_PREFILL_ROWS: Int = 2048
"""Rows one chunk of `qwen4_exp_moe_prefill_body` takes."""


struct QwenMoePrefillScratch:
    """Byte offsets of one chunk's DDR scratch, for `rows` tokens (`rows` <=
    `PREFILL_ROWS`)."""

    var total: Int
    var scores: Int
    var sh_act: Int
    var sh_down: Int
    var sh_scale: Int
    var router_idx: Int
    var router_weight: Int
    var expert_start: Int
    var expert_ids: Int
    var restore: Int
    var token_order: Int
    var expert_in: Int
    var act: Int
    var partials: Int
    var tile_out: Int
    var routed: Int

    def __init__(
        out self,
        rows: Int,
        E: Int,
        top_k: Int,
        hidden: Int,
        moe_dim: Int,
        shared_dim: Int,
    ):
        var s = Scratch()
        var slots = rows * top_k
        self.scores = s.take(rows * E, 2)
        self.sh_act = s.take(rows * shared_dim, 2)
        self.sh_down = s.take(rows * hidden, 2)
        self.sh_scale = s.take(rows, 2)
        self.router_idx = s.take(slots, 4)
        self.router_weight = s.take(slots, 2)
        self.expert_start = s.take(E + 1, 4)
        self.expert_ids = s.take(E, 4)
        self.restore = s.take(slots, 4)
        self.token_order = s.take(slots, 4)
        self.expert_in = s.take(slots * hidden, 2)
        self.act = s.take(slots * moe_dim, 2)
        self.partials = s.take(slots * hidden, 2)
        self.tile_out = s.take(DRAGONFLY_NUM_CORES * MOE_TILE_M * hidden, 2)
        self.routed = s.take(rows * hidden, 2)
        self.total = s.bytes


struct QwenMegaScratch:
    """Byte offsets of one pass's DDR scratch of the FFN Mega arm, for `rows`
    tokens (`rows` <= `MOE_PREFILL_MEGA_ROWS`); a smaller pass takes smaller
    regions from the same base."""

    var total: Int
    var scores: Int
    var sh_down: Int
    var sh_scale: Int
    var router_idx: Int
    var router_weight: Int
    var expert_start: Int
    var expert_ids: Int
    var restore: Int
    var token_order: Int
    var counts: Int
    var sh_starts: Int
    var sh_ids: Int
    var partials: Int
    var routed: Int

    def __init__(out self, rows: Int, E: Int, top_k: Int, hidden: Int):
        var s = Scratch()
        var slots = rows * top_k
        self.scores = s.take(rows * E, 2)
        self.sh_down = s.take(rows * hidden, 2)
        self.sh_scale = s.take(rows, 2)
        self.router_idx = s.take(slots, 4)
        self.router_weight = s.take(slots, 2)
        self.expert_start = s.take(E + 1, 4)
        self.expert_ids = s.take(E, 4)
        self.restore = s.take(slots, 4)
        self.token_order = s.take(slots, 4)
        self.counts = s.take(_sort_counts_bytes(E), 1)
        self.sh_starts = s.take(2, 4)
        self.sh_ids = s.take(1, 4)
        self.partials = s.take(slots * hidden, 2)
        self.routed = s.take(rows * hidden, 2)
        self.total = s.bytes


def qwen4_exp_moe_prefill_max_rows(top_k: Int) -> Int:
    """The most rows one chunk takes: `MOE_PREFILL_ROWS`. A transfer's height
    is a 16-bit field, but the combine loads the `rows * top_k` partial rows
    in 16-bit-height slices, so that field does not cap the chunk."""
    return MOE_PREFILL_ROWS


def qwen4_exp_moe_prefill_bytes(
    E: Int,
    top_k: Int,
    hidden: Int,
    moe_dim: Int,
    shared_dim: Int,
    rows_cap: Int = 0,
) -> Int:
    """Bytes of the DDR scratch the host sizes once for the whole prefill body:
    the worst-case chunk, `MOE_PREFILL_ROWS` rows."""
    var rows = min(MOE_PREFILL_ROWS, qwen4_exp_moe_prefill_max_rows(top_k))
    var old = QwenMoePrefillScratch(
        rows, E, top_k, hidden, moe_dim, shared_dim
    ).total
    if rows_cap <= 0:
        return old
    return max(
        old,
        QwenMegaScratch(
            min(rows_cap, MOE_PREFILL_MEGA_ROWS), E, top_k, hidden
        ).total,
    )


# ===----------------------------------------------------------------------=== #
# GEMMs.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def _qwen_gemm_cores[
    num_cores: Int
](C: U8Ptr, A: U8Ptr, B: U8Ptr, M: Int, K: Int, N: Int):
    """`C[M, N] = A[M, K] @ B^T` over an fp16 row-major `B[N, K]`, the output
    tiles split over every core (`qwen4_exp/hc_site.mojo::gemm_mxfp6_stage`'s
    call, B unpacked). Every thread of every core calls it."""
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M
    var p = get_matmul_params_generic[.float16](M_pad, N_pad, K_pad)
    var thread_id = UInt32(npu_thread_idx())
    DragonflyMatmulUniversal[
        .float16,
        True,
    ].run(
        A,
        B,
        U8Ptr.unsafe_dangling(),
        M,
        K,
        N,
        M_pad,
        K_pad,
        N_pad,
        p.MC,
        p.KC,
        p.NC,
        min(num_cores, Int(npu_num_cores())),
        0,
        Int(npu_core_idx()),
        thread_id,
        thread_id == UInt32(hmx_thread_id()),
        plain_store(C.unsafe_bitcast[Float16](), M, N),
    )


@inline(.never)
def _qwen_gemm_plain[
    mxfp6: Bool, mxfp4: Bool = False, mxfp8: Bool = False
](C: U8Ptr, A: U8Ptr, B: U8Ptr, M: Int, K: Int, N: Int):
    """`C[M, N] = A[M, K] @ B^T`, no epilogue, solved by this NSP alone: `B` an
    MXFP6 fixed grid (`mxfp6`; the MXFP4 / MXFP8 grid with `mxfp4` / `mxfp8`,
    GLM's `b_mxfp4` / `b_mxfp8` flags."""
    var thread_id = UInt32(npu_thread_idx())
    var is_hmx = thread_id == UInt32(hmx_thread_id())
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M
    var p = get_matmul_params_generic[.float16, mxfp6_fixed_grid=mxfp6](
        M_pad, N_pad, K_pad
    )
    DragonflyMatmulUniversal[
        .float16,
        True,
        False,  # b_packed
        False,  # b_auto_prepack
        mxfp6 and not mxfp4 and not mxfp8,  # b_mxfp6
        mxfp6,  # b_mxfp6_fixed_grid
        mxfp4,  # b_mxfp4 (GLM's MXFP4 experts: b_mxfp6 off, fixed grid on)
        mxfp8,  # b_mxfp8 (GLM's MXFP8 linears, same fixed grid)
    ].run(
        A,
        B,
        U8Ptr.unsafe_dangling(),
        M,
        K,
        N,
        M_pad,
        K_pad,
        N_pad,
        p.MC,
        p.KC,
        p.NC,
        1,
        0,
        0,
        thread_id,
        is_hmx,
        plain_store(C.unsafe_bitcast[Float16](), M, N),
    )


@inline(.never)
def _qwen_gemm_swiglu[
    mxfp6: Bool, mxfp4: Bool = False, mxfp8: Bool = False
](
    C: U8Ptr,
    A: U8Ptr,
    B: U8Ptr,
    M: Int,
    K: Int,
    N: Int,
    gate_tile: U8Ptr,
    ld: Int,
    up_pass: Bool,
):
    """One of a tile's two GEMMs over the same `A` (COPY+EDIT of `glm53/
    moe_prefill.mojo::_gemm_gate_up`): with `up_pass` False the store
    epilogue keeps the gate product in `gate_tile` (VTCM."""
    var thread_id = UInt32(npu_thread_idx())
    var is_hmx = thread_id == UInt32(hmx_thread_id())
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M
    var p = get_matmul_params_generic[.float16, mxfp6_fixed_grid=mxfp6](
        M_pad, N_pad, K_pad
    )

    @__allow_legacy_any_origin_fields
    def epilogue[
        w: SIMDLength, ot: DType
    ](row: Int, col: Int, val: SIMD[ot, w]) {
        var gate_tile, var up_pass, var ld
    } -> SIMD[ot, w]:
        var g = gate_tile.unsafe_bitcast[Scalar[ot]]()
        if not up_pass:
            g.unsafe_store[width=w](row * ld + col, val)
            return val
        return rebind[SIMD[ot, w]](
            ffn_silu[w](
                rebind[SIMD[.float16, w]](
                    g.unsafe_load[width=w](row * ld + col)
                ),
                rebind[SIMD[.float16, w]](val),
                SIMD[.float16, w](1.0),
            )
        )

    var store = EpilogueStore(C.unsafe_bitcast[Float16](), M, N, epilogue)

    DragonflyMatmulUniversal[
        .float16,
        True,
        False,
        False,
        mxfp6 and not mxfp4 and not mxfp8,
        mxfp6,
        mxfp4,
        mxfp8,
    ].run(
        A,
        B,
        U8Ptr.unsafe_dangling(),
        M,
        K,
        N,
        M_pad,
        K_pad,
        N_pad,
        p.MC,
        p.KC,
        p.NC,
        1,
        0,
        0,
        thread_id,
        is_hmx,
        store,
    )


@inline(.never)
def _qwen_ffn_tile[
    mxfp6: Bool, mxfp4: Bool = False, mxfp8: Bool = False
](
    result: U8Ptr,
    act: U8Ptr,
    a: U8Ptr,
    w_gate: U8Ptr,
    w_up: U8Ptr,
    w_down: U8Ptr,
    gate_tile: U8Ptr,
    ld: Int,
    m: Int,
    hidden: Int,
    mid: Int,
):
    """One work tile: `result[m, hidden] = down(silu(a @ gate^T) * (a @
    up^T))` over `m` rows of `a`, the activated rows going through the DDR rows
    `act` (written and read back by transfer)."""
    _qwen_gemm_swiglu[mxfp6, mxfp4, mxfp8](
        act, a, w_gate, m, hidden, mid, gate_tile, ld, False
    )
    _qwen_gemm_swiglu[mxfp6, mxfp4, mxfp8](
        act, a, w_up, m, hidden, mid, gate_tile, ld, True
    )
    _qwen_gemm_plain[mxfp6, mxfp4, mxfp8](result, act, w_down, m, mid, hidden)


# ===----------------------------------------------------------------------=== #
# Routed experts, pipelined: the routed work tiles of one core as one stream of
# weight tiles (port of `glm53/moe_prefill.mojo::_ffn_tiles_pipelined`).
# ===----------------------------------------------------------------------=== #

comptime _HMX_TILE: Int = 32
"""The HMX tile edge, the matmul's `_HMX_TILE`."""

comptime _B_RING: Int = 3
"""Compressed weight tiles in flight per core: the tile being decoded, the
next one (landed) and the one after it (in transfer)."""

comptime _MAX_K_SLICES: Int = 4
"""Most K tiles of a gate or up product (`hidden / KC`) the pipeline keeps
croutonized for both products."""

comptime MOE_PREFILL_V2_BIT: Int = 1 << 16
"""Bit of a layer's prefill flags int (the launch slot `hca_flags` fills at
decode; no prefill kernel reads it otherwise) that runs the routed work tiles
through `_qwen_routed_pipelined`. Same output bits as the matmul path."""


def moe_prefill_v2_flags() -> Int:
    """Returns `MOE_PREFILL_V2_BIT`. The layer launchers pass it as a kernel
    int, since a `-D` does not reach the graph-built kernels."""
    return MOE_PREFILL_V2_BIT


comptime MOE_PREFILL_MEGA_BIT: Int = 1 << 17
"""Bit of a layer's prefill flags int that runs the MoE body on the FFN Mega
HMX arm (`qwen4_exp_moe_prefill_mega_body`) instead of `_qwen_routed_pipelined`
and the stages around it."""

comptime MOE_PREFILL_ROLES_BIT: Int = 1 << 18
"""Bit of a layer's prefill flags int that runs the FFN Mega calls of
`qwen4_exp_moe_prefill_mega_body` with the thread roles of the launch they
sit in (`ffn_mega_kernel`'s `remap_roles`): the HMX / DMA thread on thread 4."""

comptime MOE_PREFILL_MEGA_ROWS: Int = 4224
"""Rows one pass of `qwen4_exp_moe_prefill_mega_body` takes: the partials arena
of the FFN Mega arm holds `MOE_PREFILL_MEGA_ROWS * TOP_K` rows, one pass
covering a 4,100-token prompt."""

comptime _MEGA_SHARED_MC: Int = 256
"""Rows of one unit of the shared expert's FFN Mega call: 4,096 rows are 16
units, one per core."""


def moe_prefill_mega_flags() -> Int:
    """Returns `MOE_PREFILL_MEGA_BIT | MOE_PREFILL_ROLES_BIT`. The layer
    launchers pass it as a kernel int, since a `-D` does not reach the
    graph-built kernels."""
    return MOE_PREFILL_MEGA_BIT | MOE_PREFILL_ROLES_BIT


@fieldwise_init
struct _RWork(ImplicitlyCopyable, RegisterPassable):
    """One routed work tile: `m` expert-order rows from row `r0` of
    `expert_in`, all routed to `expert`."""

    var r0: Int
    var m: Int
    var expert: Int


@fieldwise_init
struct _Geo(ImplicitlyCopyable, RegisterPassable):
    """`DragonflyMatmulUniversal`'s tiling of one `[M, K] x [N, K]^T` product on an
    MXFP6 fixed grid."""

    var MC: Int
    var KC: Int
    var NC: Int
    var M_pad: Int
    var N_pad: Int
    var num_k: Int
    var num_n: Int


def _geo(M: Int, K: Int, N: Int) -> _Geo:
    """The tiling `_qwen_gemm_swiglu[True]` and `_qwen_gemm_plain[True]` run
    at this shape."""
    var M_pad = ceildiv(M, _HMX_TILE) * _HMX_TILE
    var N_pad = ceildiv(N, _HMX_TILE) * _HMX_TILE
    var K_pad = ceildiv(K, _HMX_TILE) * _HMX_TILE
    var p = get_matmul_params_generic[.float16, mxfp6_fixed_grid=True](
        M_pad, N_pad, K_pad
    )
    return _Geo(
        p.MC,
        p.KC,
        p.NC,
        M_pad,
        N_pad,
        ceildiv(K_pad, p.KC),
        ceildiv(N_pad, p.NC),
    )


@fieldwise_init
struct _Step(ImplicitlyCopyable, RegisterPassable):
    """One weight tile of a work tile's stream: `kind` 0, 1, 2 for the gate,
    up and down products, at K tile `pc` and N tile `jc` of that product."""

    var kind: Int
    var pc: Int
    var jc: Int
    var kc: Int
    var nc: Int
    var nc_curr: Int
    var K_real: Int
    var N_real: Int


def _num_steps(w: _RWork, hidden: Int, mid: Int) -> Int:
    var gu = _geo(w.m, hidden, mid)
    return 2 * gu.num_k * gu.num_n + _geo(w.m, mid, hidden).num_n


def _step(w: _RWork, s: Int, hidden: Int, mid: Int) -> _Step:
    """Step `s` of work tile `w`: for the gate product then the up product,
    each N tile's K tiles in order (the matmul's per-tile fold order), then
    the N tiles of the down product."""
    var gu = _geo(w.m, hidden, mid)
    var per = gu.num_k * gu.num_n
    if s < 2 * per:
        var r = s % per
        var jc = r // gu.num_k
        return _Step(
            s // per,
            r % gu.num_k,
            jc,
            gu.KC,
            gu.NC,
            min(gu.N_pad - jc * gu.NC, gu.NC),
            hidden,
            mid,
        )
    var d = _geo(w.m, mid, hidden)
    var jc = s - 2 * per
    return _Step(
        2, 0, jc, d.KC, d.NC, min(d.N_pad - jc * d.NC, d.NC), mid, hidden
    )


def _routed_at(
    tile: Int, esi: U32Ptr, eid: I32Ptr, mut e: Int, mut before: Int
) -> _RWork:
    """Routed work tile `tile`: each active expert's runs of `MOE_TILE_M` rows
    in expert order. `e` and `before` (the tiles of the experts before `e`)
    only move forward, so `tile` must not decrease between calls."""
    var m_e = Int(esi[e + 1] - esi[e])
    while tile >= before + ceildiv(m_e, MOE_TILE_M):
        before += ceildiv(m_e, MOE_TILE_M)
        e += 1
        m_e = Int(esi[e + 1] - esi[e])
    var local = (tile - before) * MOE_TILE_M
    return _RWork(
        Int(esi[e]) + local, min(MOE_TILE_M, m_e - local), Int(eid[e])
    )


@fieldwise_init
struct _Next(ImplicitlyCopyable, RegisterPassable):
    """A step of the stream, if `valid`: its work tile and weight tile."""

    var valid: Bool
    var work: _RWork
    var step: _Step


def _ahead(
    w: _RWork,
    wn: _RWork,
    has_n: Bool,
    steps: Int,
    s: Int,
    d: Int,
    hidden: Int,
    mid: Int,
) -> _Next:
    """The step `d` steps after step `s` of `w` (`steps` long), in `w` or in
    the next work tile `wn`; `d` is at most the steps of `wn` (at least 3)."""
    if s + d < steps:
        return _Next(True, w, _step(w, s + d, hidden, mid))
    if has_n:
        return _Next(True, wn, _step(wn, s + d - steps, hidden, mid))
    return _Next(False, w, _step(w, 0, hidden, mid))


@always_inline
def _b_weights(
    w: _RWork,
    kind: Int,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    gu_e_bytes: Int,
    up_bytes: Int,
    dn_e_bytes: Int,
) -> U8Ptr:
    """The MXFP6 grid of step kind `kind` of `w`'s expert: the gate half or
    the up half of its gate-up grid, or its down grid."""
    if kind == 2:
        return w_down.unsafe_offset(w.expert * dn_e_bytes)
    var gu = w_gate_up.unsafe_offset(w.expert * gu_e_bytes)
    return gu.unsafe_offset(up_bytes) if kind == 1 else gu


@always_inline
def _issue_b[mxfp4: Bool = False](B: U8Ptr, st: _Step, dst: U8Ptr) -> UInt32:
    """Starts the transfer of one MXFP6 (or, `mxfp4`, MXFP4) weight tile. DMA
    thread only."""
    return _dma_b[True, False, not mxfp4, True, mxfp4, False](
        True,
        UInt32(npu_thread_idx()),
        B,
        st.pc,
        st.jc,
        st.kc,
        st.nc,
        st.K_real,
        st.N_real,
        dst,
    )


@always_inline
def _decode_b[mxfp4: Bool = False](lane: U8Ptr, bc: U8Ptr, st: _Step):
    """Decodes one landed MXFP6 (or, `mxfp4`, MXFP4) weight tile into the HMX
    operand `bc`. HVX threads only."""
    _decompress_mxfp6_b_tile_generic[mxfp4, False](
        UInt32(npu_thread_idx()), lane, bc, st.kc, st.nc_curr
    )


@always_inline
def _to_row_major(dst: U8Ptr, src: U8Ptr, mc: Int, nc: Int):
    """`finalize_generic_tile` from `src` to `dst`, without its barrier."""
    var tid = UInt32(npu_thread_idx())
    var flat = hmx_flat_dims_yd(mc, nc)
    var cr = hmx_crouton_dims_from_flat(flat)
    if tid < UInt32(NUM_CROUTON_HVX):
        comptime for rep in range(CONVERT_REPLICATION):
            _ = hmx_matmul_crouton_to_rm_16b(
                dst,
                src,
                Pointer(to=flat).unsafe_bitcast[UInt8](),
                Pointer(to=cr).unsafe_bitcast[UInt8](),
                Int32(Int(tid) + rep * NUM_CROUTON_HVX),
            )


@always_inline
def _croutonize_a(dst: U8Ptr, src: U8Ptr, mc: Int, kc: Int):
    """`_croutonize_a_tile_generic` of an `[mc, kc]` row-major tile."""
    var flat = hmx_flat_dims_yd(_HMX_TILE, kc)
    _croutonize_a_tile_generic(
        UInt32(npu_thread_idx()),
        src,
        dst,
        hmx_crouton_dims_from_flat(flat),
        flat,
        kc,
        mc // _HMX_TILE,
    )


@fieldwise_init
struct _Pick(ImplicitlyCopyable, RegisterPassable):
    """The next routed work tile of a core, if `valid`."""

    var valid: Bool
    var work: _RWork


@always_inline
def _tile_cost(m: Int) -> Int:
    """A work tile's relative time: the decode of its weights (as long as
    about 48 rows of HMX work) plus its rows in HMX tiles (GLM's model)."""
    return 3 + 2 * ceildiv(m, _HMX_TILE)


def _next_pick(
    mut sim_t: Int,
    mut loads: StaticTuple[Int, DRAGONFLY_NUM_CORES],
    core: Int,
    cores: Int,
    tiles: Int,
    esi: U32Ptr,
    eid: I32Ptr,
    mut e: Int,
    mut before: Int,
) -> _Pick:
    """Deals the routed work tiles from `sim_t` on in order, each to the core
    with the least `_tile_cost` so far (the lowest index on a tie), up to the
    next one `core` gets."""
    while sim_t < tiles:
        var w = _routed_at(sim_t, esi, eid, e, before)
        sim_t += 1
        var best = 0
        for c in range(1, cores):
            if loads[c] < loads[best]:
                best = c
        loads[best] += _tile_cost(w.m)
        if best == core:
            return _Pick(True, w)
    return _Pick(False, _RWork(0, 0, 0))


@always_inline
def _vtcm_bytes(n: Int) -> Int:
    return align_up(n, HMX_ALIGNMENT)


def _lane_bytes[mxfp4: Bool = False](gu: _Geo, d: _Geo) -> Int:
    """The largest compressed weight tile of either product."""
    comptime w_e = FFN_W_MXFP4 if mxfp4 else FFN_W_MXFP6
    return (
        max(
            ceildiv(gu.NC, _TILE_ROWS) * ceildiv(gu.KC, _CHUNK_K),
            ceildiv(d.NC, _TILE_ROWS) * ceildiv(d.KC, _CHUNK_K),
        )
        * _w_chunk_bytes[w_e]
    )


def _qwen_pipe_vtcm_bytes[mxfp4: Bool = False](hidden: Int, mid: Int) -> Int:
    """VTCM of `_qwen_routed_pipelined` for expert width `mid`, or -1 when some
    tile height has a tiling the pipeline does not run: more than one M tile,
    a K or down-N tail, gate/up tiles that change with the height."""
    var top = MOE_TILE_M
    var gu = _geo(top, hidden, mid)
    var d = _geo(top, mid, hidden)
    for m in range(_HMX_TILE, top + 1, _HMX_TILE):
        var g = _geo(m, hidden, mid)
        var dm = _geo(m, mid, hidden)
        if (
            g.MC != g.M_pad
            or dm.MC != dm.M_pad
            or g.KC != gu.KC
            or g.NC != gu.NC
            or g.num_k > _MAX_K_SLICES
            or hidden != g.num_k * g.KC
            or dm.num_k != 1
            or dm.KC != g.N_pad
            or dm.NC != d.NC
            or hidden != dm.num_n * dm.NC
        ):
            return -1
    var c_bytes = _vtcm_bytes(top * max(gu.NC, d.NC) * 2)
    return (
        HMX_ALIGNMENT
        + 2 * gu.num_k * _vtcm_bytes(top * gu.KC * 2)
        + _vtcm_bytes(top * d.KC * 2)
        + 2 * _vtcm_bytes(max(gu.KC * gu.NC, d.KC * d.NC) * 2)
        + _B_RING * _vtcm_bytes(_lane_bytes[mxfp4](gu, d))
        + 3 * c_bytes
        + 2 * _vtcm_bytes(top * gu.N_pad * 2)
        + 2 * _vtcm_bytes(top * d.NC * 2)
        + _vtcm_bytes(top * 4)
    )


def _qwen_pipe_fits[mxfp4: Bool = False](hidden: Int, mid: Int) -> Bool:
    """Whether `_qwen_routed_pipelined` runs this shape below the VTCM slack
    (the routing tables and the shared tiles' gate tile live there)."""
    var bytes = _qwen_pipe_vtcm_bytes[mxfp4](hidden, mid)
    return bytes >= 0 and bytes <= GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK


@always_inline
def _scatter_rows(
    tid: UInt32,
    partials: F16Ptr,
    src: F16Ptr,
    token_expert_order: U32Ptr,
    teo_v: U32Ptr,
    r0: Int,
    m: Int,
    hidden: Int,
) -> UInt32:
    """`partials[teo[r0 + j]] = src[j]` for the `m` rows of one work tile (the
    token-order write-back), one 1-D transfer per row; the last
    row is an ordering point, so the returned handle covers them all."""
    _ = DMAOps.wait(
        DMAOps.submit_linear_copy(
            tid,
            token_expert_order.unsafe_offset(r0).unsafe_bitcast[UInt8](),
            m * 4,
            teo_v.unsafe_bitcast[UInt8](),
            0,
        )
    )
    var handle: UInt32 = 0
    for j in range(m):
        var last = j == m - 1
        handle = DMAOps.submit_linear(
            tid,
            src.unsafe_offset(j * hidden).unsafe_bitcast[UInt8](),
            UInt32(hidden * 2),
            partials.unsafe_offset(Int(teo_v[j]) * hidden).unsafe_bitcast[
                UInt8
            ](),
            last,
            UInt32(1) if last and m > 1 else UInt32(0),
        )
    return handle


# The vector loops of `_qwen_routed_pipelined` live in non-inlined helpers:
# inlined, the compiler hoists their vector constants above the role branch,
# where the HMX and DMA threads also run them and can deadlock the core.
@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _fold_k_tile(acc: U8Ptr, cc: U8Ptr, total_chunks: Int, first: Bool):
    """`acc = cc` on the first K tile, else `acc += cc`. HVX threads only."""
    var tid = Int(npu_thread_idx())
    var c16 = cc.unsafe_bitcast[Float16]()
    var o16 = acc.unsafe_bitcast[Float16]()
    if first:
        for chunk in range(tid, total_chunks, NUM_HVX):
            var off = chunk * _VEC_W
            o16.unsafe_offset(off).unsafe_store(
                c16.unsafe_offset(off).unsafe_load[width=_VEC_W]()
            )
    else:
        for chunk in range(tid, total_chunks, NUM_HVX):
            var off = chunk * _VEC_W
            o16.unsafe_offset(off).unsafe_store(
                o16.unsafe_offset(off).unsafe_load[width=_VEC_W]()
                + c16.unsafe_offset(off).unsafe_load[width=_VEC_W]()
            )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _copy_gate_rows(
    rm: U8Ptr, gate_rm: U8Ptr, mc: Int, n: Int, ld_a: Int, col0: Int
):
    """Keeps a gate tile's `mc` rows of `n` columns. HVX threads only."""
    var tid = Int(npu_thread_idx())
    var r16 = rm.unsafe_bitcast[Float16]()
    var g16 = gate_rm.unsafe_bitcast[Float16]()
    for r in range(tid, mc, NUM_HVX):
        var src = r16.unsafe_offset(r * n)
        var dst = g16.unsafe_offset(r * ld_a + col0)
        for c in range(0, n, _SUM_LANES):
            dst.unsafe_offset(c).unsafe_store[width=_SUM_LANES](
                src.unsafe_offset(c).unsafe_load[width=_SUM_LANES]()
            )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _swiglu_rows(
    rm: U8Ptr,
    gate_rm: U8Ptr,
    act_v: U8Ptr,
    mc: Int,
    n: Int,
    ld_a: Int,
    col0: Int,
    mid: Int,
):
    """`silu(gate) * up` over a tile's real columns, zeros after. HVX only."""
    var tid = Int(npu_thread_idx())
    var r16 = rm.unsafe_bitcast[Float16]()
    var g16 = gate_rm.unsafe_bitcast[Float16]()
    var a16 = act_v.unsafe_bitcast[Float16]()
    var n_real = min(mid - col0, n)
    var n_wide = n_real - n_real % _VEC_W
    for r in range(tid, mc, NUM_HVX):
        var up = r16.unsafe_offset(r * n)
        var gate = g16.unsafe_offset(r * ld_a + col0)
        var out = a16.unsafe_offset(r * ld_a + col0)
        for c in range(0, n_wide, _VEC_W):
            out.unsafe_offset(c).unsafe_store[width=_VEC_W](
                ffn_silu[_VEC_W](
                    gate.unsafe_offset(c).unsafe_load[width=_VEC_W](),
                    up.unsafe_offset(c).unsafe_load[width=_VEC_W](),
                    SIMD[.float16, _VEC_W](1.0),
                )
            )
        for c in range(n_wide, n_real):
            out.unsafe_offset(c).unsafe_store[width=1](
                ffn_silu[1](
                    gate.unsafe_offset(c).unsafe_load[width=1](),
                    up.unsafe_offset(c).unsafe_load[width=1](),
                    SIMD[.float16, 1](1.0),
                )
            )
        for c in range(max(n_real, 0), n):
            out.unsafe_offset(c).unsafe_store[width=1](SIMD[.float16, 1](0))


@inline(.never)
def _qwen_routed_pipelined[
    mxfp4: Bool = False
](
    partials: F16Ptr,
    expert_in: F16Ptr,
    tile_out: F16Ptr,
    token_expert_order: U32Ptr,
    esi: U32Ptr,
    eid: I32Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    gu_e_bytes: Int,
    up_bytes: Int,
    dn_e_bytes: Int,
    shared_tiles: Int,
    sh_m: Int,
    tiles: Int,
    hidden: Int,
    mid: Int,
    rows: Int,
    cores: Int,
):
    """This core's routed work tiles with the products, the fp16 sums over K and
    the activation of `_qwen_ffn_tile[True]`, so every output bit is the
    same, but the weight tiles of all of them form one stream (GLM M1."""
    var tid = UInt32(npu_thread_idx())
    var is_hmx = tid == UInt32(hmx_thread_id())
    var is_hvx = tid < UInt32(NUM_HVX)
    var core = Int(npu_core_idx())
    var loads = StaticTuple[Int, DRAGONFLY_NUM_CORES]()
    for c in range(DRAGONFLY_NUM_CORES):
        loads[c] = 0
    for t in range(shared_tiles):
        loads[t % cores] += _tile_cost(min(sh_m, rows - t * sh_m))
    var sim_t = 0
    var e = 0
    var before = 0
    var pick = _next_pick(sim_t, loads, core, cores, tiles, esi, eid, e, before)
    if not pick.valid:
        return

    var top = MOE_TILE_M
    var gu0 = _geo(top, hidden, mid)
    var d0 = _geo(top, mid, hidden)
    var nk = gu0.num_k
    var ld_a = gu0.N_pad
    var lane_bytes = _vtcm_bytes(_lane_bytes[mxfp4](gu0, d0))
    var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
    # The HMX bias init writes at the VTCM base, and the next work tile's
    # rows of `A` land while HMX runs.
    _ = vtcm.alloc(HMX_ALIGNMENT)
    var a_bytes = _vtcm_bytes(top * gu0.KC * 2)
    var a_raw = vtcm.alloc(nk * a_bytes)
    var a_cr = vtcm.alloc(nk * a_bytes)
    var ad_cr = vtcm.alloc(top * d0.KC * 2)
    var bc_bytes = _vtcm_bytes(max(gu0.KC * gu0.NC, d0.KC * d0.NC) * 2)
    var bc = vtcm.alloc(2 * bc_bytes)
    var lanes = vtcm.alloc(_B_RING * lane_bytes)
    var c_bytes = _vtcm_bytes(top * max(gu0.NC, d0.NC) * 2)
    var cc = vtcm.alloc(c_bytes)
    var acc = vtcm.alloc(c_bytes)
    var rm = vtcm.alloc(c_bytes)
    var gate_rm = vtcm.alloc(top * ld_a * 2)
    var act_v = vtcm.alloc(top * ld_a * 2)
    var stage_bytes = _vtcm_bytes(top * d0.NC * 2)
    var stage = vtcm.alloc(2 * stage_bytes)
    var teo_v = vtcm.alloc(top * 4).unsafe_bitcast[UInt32]()
    var out_c = tile_out.unsafe_offset(core * MOE_TILE_M * hidden)

    var w = pick.work
    pick = _next_pick(sim_t, loads, core, cores, tiles, esi, eid, e, before)
    var has_n = pick.valid
    var wn = pick.work
    var steps = _num_steps(w, hidden, mid)

    var hb = StaticTuple[UInt32, _B_RING]()
    var ha = StaticTuple[UInt32, _MAX_K_SLICES]()
    var g = 0
    if is_hmx:
        for k in range(nk):
            ha[k] = _dma_a_tile_generic(
                tid,
                expert_in.unsafe_offset(w.r0 * hidden).unsafe_bitcast[UInt8](),
                a_raw.unsafe_offset(k * a_bytes),
                0,
                k,
                w.m,
                gu0.KC,
                hidden,
            )
        for d in range(_B_RING):
            var nx = _ahead(w, wn, has_n, steps, 0, d, hidden, mid)
            if nx.valid:
                hb[d] = _issue_b[mxfp4](
                    _b_weights(
                        nx.work,
                        nx.step.kind,
                        w_gate_up,
                        w_down,
                        gu_e_bytes,
                        up_bytes,
                        dn_e_bytes,
                    ),
                    nx.step,
                    lanes.unsafe_offset(d * lane_bytes),
                )
        for k in range(nk):
            _ = qshim_udma_wait(ha[k])
        _ = qshim_udma_wait(hb[0])
    sync_threads(tid)
    var gu_w = _geo(w.m, hidden, mid)
    for k in range(gu_w.num_k):
        _croutonize_a(
            a_cr.unsafe_offset(k * a_bytes),
            a_raw.unsafe_offset(k * a_bytes),
            gu_w.MC,
            gu_w.KC,
        )
    if is_hvx:
        _decode_b[mxfp4](lanes, bc, _step(w, 0, hidden, mid))
    if is_hmx:
        var nx = _ahead(w, wn, has_n, steps, 0, 1, hidden, mid)
        if nx.valid:
            _ = qshim_udma_wait(hb[1])
    sync_threads(tid)

    # A down tile waiting for its store (`pend`), the store in flight
    # (`store_live`), and the scatter in flight (`scatter_live`). `*_last`
    # marks a work tile's last down tile, whose landing starts its scatter.
    var pend = False
    var pend_src = stage
    var pend_dst = stage
    var pend_w = 0
    var pend_last = False
    var pend_r0 = 0
    var pend_m = 0
    var store_live = False
    var store_last = False
    var store_r0 = 0
    var store_m = 0
    var h_store: UInt32 = 0
    var scatter_live = False
    var h_scatter: UInt32 = 0

    while True:
        var gu = _geo(w.m, hidden, mid)
        var dg = _geo(w.m, mid, hidden)
        if is_hmx and has_n:
            var gn = _geo(wn.m, hidden, mid)
            for k in range(gn.num_k):
                ha[k] = _dma_a_tile_generic(
                    tid,
                    expert_in.unsafe_offset(wn.r0 * hidden).unsafe_bitcast[
                        UInt8
                    ](),
                    a_raw.unsafe_offset(k * a_bytes),
                    0,
                    k,
                    wn.m,
                    gn.KC,
                    hidden,
                )
        for s in range(steps):
            var st = _step(w, s, hidden, mid)
            var is_down = st.kind == 2
            var mc = dg.MC if is_down else gu.MC
            if is_hmx:
                # Lane `g % _B_RING` was decoded in the previous phase.
                var nx3 = _ahead(w, wn, has_n, steps, s, 3, hidden, mid)
                if nx3.valid:
                    hb[(g + 3) % _B_RING] = _issue_b[mxfp4](
                        _b_weights(
                            nx3.work,
                            nx3.step.kind,
                            w_gate_up,
                            w_down,
                            gu_e_bytes,
                            up_bytes,
                            dn_e_bytes,
                        ),
                        nx3.step,
                        lanes.unsafe_offset(((g + 3) % _B_RING) * lane_bytes),
                    )
                var h_new: UInt32 = 0
                if pend:
                    if store_live and store_last:
                        _ = qshim_udma_wait(h_store)
                        store_live = False
                        if scatter_live:
                            _ = qshim_udma_wait(h_scatter)
                        h_scatter = _scatter_rows(
                            tid,
                            partials,
                            out_c,
                            token_expert_order,
                            teo_v,
                            store_r0,
                            store_m,
                            hidden,
                        )
                        scatter_live = True
                    if scatter_live:
                        _ = qshim_udma_wait(h_scatter)
                        scatter_live = False
                    h_new = DMAOps.submit_2d(
                        tid,
                        pend_src,
                        pend_dst,
                        UInt32(pend_m),
                        UInt32(pend_w * 2),
                        UInt32(hidden * 2),
                        UInt32(pend_w * 2),
                        0,
                    )
                var a_op = (
                    ad_cr if is_down else a_cr.unsafe_offset(st.pc * a_bytes)
                ).as_imm()
                _ = hmx_matmul_bias_init_16b()
                var dims = HMXMatmulDims(mc, st.nc_curr, st.kc)
                _ = hmx_crouton_matmul_16b(
                    cc,
                    a_op,
                    bc.unsafe_offset((g % 2) * bc_bytes),
                    Pointer(to=dims),
                    clear_acc=True,
                    write_dst=True,
                )
                if store_live:
                    _ = qshim_udma_wait(h_store)
                    if store_last:
                        if scatter_live:
                            _ = qshim_udma_wait(h_scatter)
                        h_scatter = _scatter_rows(
                            tid,
                            partials,
                            out_c,
                            token_expert_order,
                            teo_v,
                            store_r0,
                            store_m,
                            hidden,
                        )
                        scatter_live = True
                store_live = pend
                store_last = pend_last
                store_r0 = pend_r0
                store_m = pend_m
                h_store = h_new
                pend = False
            if is_hvx:
                var nx = _ahead(w, wn, has_n, steps, s, 1, hidden, mid)
                if nx.valid:
                    _decode_b[mxfp4](
                        lanes.unsafe_offset(((g + 1) % _B_RING) * lane_bytes),
                        bc.unsafe_offset(((g + 1) % 2) * bc_bytes),
                        nx.step,
                    )
            sync_threads(tid)

            if is_down:
                _to_row_major(
                    stage.unsafe_offset((st.jc % 2) * stage_bytes),
                    cc,
                    mc,
                    st.nc_curr,
                )
            elif is_hvx:
                _fold_k_tile(acc, cc, (mc * st.nc_curr) // _VEC_W, st.pc == 0)
            if is_hmx:
                var nx2 = _ahead(w, wn, has_n, steps, s, 2, hidden, mid)
                if nx2.valid:
                    _ = qshim_udma_wait(hb[(g + 2) % _B_RING])
                if is_down:
                    pend = True
                    pend_src = stage.unsafe_offset((st.jc % 2) * stage_bytes)
                    pend_dst = out_c.unsafe_offset(
                        st.jc * st.nc
                    ).unsafe_bitcast[UInt8]()
                    pend_w = st.nc_curr
                    pend_last = st.jc == dg.num_n - 1
                    pend_r0 = w.r0
                    pend_m = w.m
            sync_threads(tid)

            if not is_down and st.pc == gu.num_k - 1:
                # One gate or up N tile is complete: unpack it, then keep the
                # gate columns, or apply `silu(gate) * up` per column as the
                # matmul's store epilogue does (vectors of `_VEC_W`, then...
                _to_row_major(rm, acc, mc, st.nc_curr)
                sync_threads(tid)
                if is_hvx:
                    if st.kind == 0:
                        _copy_gate_rows(
                            rm, gate_rm, mc, st.nc_curr, ld_a, st.jc * st.nc
                        )
                    else:
                        _swiglu_rows(
                            rm,
                            gate_rm,
                            act_v,
                            mc,
                            st.nc_curr,
                            ld_a,
                            st.jc * st.nc,
                            mid,
                        )
                sync_threads(tid)
                if st.kind == 1 and st.jc == gu.num_n - 1:
                    _croutonize_a(ad_cr, act_v, dg.MC, dg.KC)
                    sync_threads(tid)
            if s == steps - 1 and has_n:
                var gn = _geo(wn.m, hidden, mid)
                if is_hmx:
                    for k in range(gn.num_k):
                        _ = qshim_udma_wait(ha[k])
                sync_threads(tid)
                for k in range(gn.num_k):
                    _croutonize_a(
                        a_cr.unsafe_offset(k * a_bytes),
                        a_raw.unsafe_offset(k * a_bytes),
                        gn.MC,
                        gn.KC,
                    )
                sync_threads(tid)
            g += 1

        if not has_n:
            break
        w = wn
        steps = _num_steps(w, hidden, mid)
        pick = _next_pick(sim_t, loads, core, cores, tiles, esi, eid, e, before)
        has_n = pick.valid
        wn = pick.work

    if is_hmx:
        if store_live:
            _ = qshim_udma_wait(h_store)
            if store_last:
                if scatter_live:
                    _ = qshim_udma_wait(h_scatter)
                h_scatter = _scatter_rows(
                    tid,
                    partials,
                    out_c,
                    token_expert_order,
                    teo_v,
                    store_r0,
                    store_m,
                    hidden,
                )
                scatter_live = True
        if pend:
            if scatter_live:
                _ = qshim_udma_wait(h_scatter)
                scatter_live = False
            _ = qshim_udma_wait(
                DMAOps.submit_2d(
                    tid,
                    pend_src,
                    pend_dst,
                    UInt32(pend_m),
                    UInt32(pend_w * 2),
                    UInt32(hidden * 2),
                    UInt32(pend_w * 2),
                    0,
                )
            )
            if pend_last:
                h_scatter = _scatter_rows(
                    tid,
                    partials,
                    out_c,
                    token_expert_order,
                    teo_v,
                    pend_r0,
                    pend_m,
                    hidden,
                )
                scatter_live = True
        if scatter_live:
            _ = qshim_udma_wait(h_scatter)
    # The next stage reads `partials` after the caller's global barrier;
    # this core's scatter has landed by here.
    sync_threads(tid)


@inline(.never)
def qwen_prefill_ffn_body[
    num_cores: Int,
    pipelined: Bool = QWEN4_EXP_MOE_PREFILL_PIPE,
    mxfp4: Bool = False,
    shared_mx8: Bool = False,
](
    sh_down: F16Ptr,
    partials: F16Ptr,
    sh_act: F16Ptr,
    act: F16Ptr,
    x: F16Ptr,
    expert_in: F16Ptr,
    expert_start_indices: U32Ptr,
    expert_ids: I32Ptr,
    token_expert_order: U32Ptr,
    tile_out: F16Ptr,
    w_sh_gate: F16Ptr,
    w_sh_up: F16Ptr,
    w_sh_down: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    E: Int,
    hidden: Int,
    moe_dim: Int,
    shared_dim: Int,
    rows: Int,
    routed_pipe: Bool = False,
):
    """The shared expert's `sh_down[t] = down(silu(gate) * up)` over fp16 grids,
    or with `shared_mx8` (`w_fmt` bit 2) over MXFP8 grids read in place by
    the HMX matmul (`w_sh_gate` is then the layer's `moe_shared_gu8`."""
    var tid = UInt32(npu_thread_idx())
    var cores = min(num_cores, Int(npu_num_cores()))
    var core = Int(npu_core_idx())

    var ld_r = align_up(moe_dim, _VEC_W)
    var ld_s = align_up(shared_dim, _VEC_W)
    var sh_m = max(
        32, min(_SHARED_TILE_M, (_GATE_TILE_BYTES // (ld_s * 2)) // 32 * 32)
    )
    var gate_bytes = align_up(max(MOE_TILE_M * ld_r, sh_m * ld_s) * 2, 128)

    var slack = (
        VTCMAllocator()
        .base.unsafe_offset(GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK)
        .unsafe_origin_cast[MutUnsafeAnyOrigin]()
    )
    var gate_tile = slack
    var esi = slack.unsafe_offset(gate_bytes).unsafe_bitcast[UInt32]()
    var eid = esi.unsafe_offset(align_up(E + 1, 32)).unsafe_bitcast[Int32]()
    var teo = eid.unsafe_offset(align_up(E, 32)).unsafe_bitcast[UInt32]()
    if tid == 0:
        var h_esi = DMAOps.submit_linear_copy(
            UInt32(0),
            expert_start_indices.unsafe_bitcast[UInt8](),
            (E + 1) * 4,
            esi.unsafe_bitcast[UInt8](),
            0,
        )
        var h_eid = DMAOps.submit_linear_copy(
            UInt32(0),
            expert_ids.unsafe_bitcast[UInt8](),
            E * 4,
            eid.unsafe_bitcast[UInt8](),
            0,
        )
        _ = DMAOps.wait(h_esi)
        _ = DMAOps.wait(h_eid)
    sync_threads(tid)

    var shared_tiles = ceildiv(rows, sh_m)
    var tiles = shared_tiles
    for e in range(E):
        tiles += ceildiv(Int(esi[e + 1] - esi[e]), MOE_TILE_M)

    comptime w_e = FFN_W_MXFP4 if mxfp4 else FFN_W_MXFP6
    var leg = align_up(moe_dim, _TILE_ROWS)
    var k_chunks = ceildiv(hidden, _CHUNK_K)
    var gu_e_bytes = (
        ceildiv(2 * leg, _TILE_ROWS) * k_chunks * _w_chunk_bytes[w_e]
    )
    var up_bytes = (leg // _TILE_ROWS) * k_chunks * _w_chunk_bytes[w_e]
    var dn_e_bytes = (
        ceildiv(hidden, _TILE_ROWS)
        * ceildiv(moe_dim, _CHUNK_K)
        * _w_chunk_bytes[w_e]
    )

    var pipe = False
    if pipelined or routed_pipe:
        pipe = _qwen_pipe_fits[mxfp4](hidden, moe_dim)

    var e = 0
    var before = 0
    var tile = core
    while tile < (shared_tiles if pipe else tiles):
        if tile < shared_tiles:
            var r0 = tile * sh_m
            var sh_up = w_sh_up.unsafe_bitcast[UInt8]()
            comptime if shared_mx8:
                sh_up = w_sh_gate.unsafe_bitcast[UInt8]().unsafe_offset(
                    mx8_grid_bytes(shared_dim, hidden)
                )
            _qwen_ffn_tile[shared_mx8, False, shared_mx8](
                sh_down.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
                sh_act.unsafe_offset(r0 * shared_dim).unsafe_bitcast[UInt8](),
                x.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
                w_sh_gate.unsafe_bitcast[UInt8](),
                sh_up,
                w_sh_down.unsafe_bitcast[UInt8](),
                gate_tile,
                ld_s,
                min(sh_m, rows - r0),
                hidden,
                shared_dim,
            )
        else:
            var routed = tile - shared_tiles
            var m_e = Int(esi[e + 1] - esi[e])
            while routed >= before + ceildiv(m_e, MOE_TILE_M):
                before += ceildiv(m_e, MOE_TILE_M)
                e += 1
                m_e = Int(esi[e + 1] - esi[e])
            var local = (routed - before) * MOE_TILE_M
            var r0 = Int(esi[e]) + local
            var m = min(MOE_TILE_M, m_e - local)
            var expert = Int(eid[e])
            var w_gu = w_gate_up.unsafe_offset(expert * gu_e_bytes)
            var out_c = tile_out.unsafe_offset(core * MOE_TILE_M * hidden)
            # The tile's `teo` slice needs only the sort's table, so it lands
            # under the three GEMMs: thread 0 issues no DMA inside them (the
            # matmul's DMAs are the HMX thread's), and the previous tile read...
            var h_teo: UInt32 = 0
            if tid == 0:
                h_teo = DMAOps.submit_linear_copy(
                    UInt32(0),
                    token_expert_order.unsafe_offset(r0).unsafe_bitcast[
                        UInt8
                    ](),
                    m * 4,
                    teo.unsafe_bitcast[UInt8](),
                    0,
                )
            _qwen_ffn_tile[True, mxfp4](
                out_c.unsafe_bitcast[UInt8](),
                act.unsafe_offset(r0 * moe_dim).unsafe_bitcast[UInt8](),
                expert_in.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
                w_gu,
                w_gu.unsafe_offset(up_bytes),
                w_down.unsafe_offset(expert * dn_e_bytes),
                gate_tile,
                ld_r,
                m,
                hidden,
                moe_dim,
            )
            # Token-order write-back: the tile's `m` result rows
            # scatter to `partials[teo[r0 + j]]` by one 1-D DMA each (5 KB, full
            # width).
            if tid == 0:
                _ = DMAOps.wait(h_teo)
                var handle: UInt32 = 0
                for j in range(m):
                    var last = j == m - 1
                    handle = DMAOps.submit_linear(
                        UInt32(0),
                        out_c.unsafe_offset(j * hidden).unsafe_bitcast[UInt8](),
                        UInt32(hidden * 2),
                        partials.unsafe_offset(
                            Int(teo[j]) * hidden
                        ).unsafe_bitcast[UInt8](),
                        last,
                        UInt32(1) if last and m > 1 else UInt32(0),
                    )
                _ = DMAOps.wait(handle)
            sync_threads(tid)
        tile += cores
    if pipe:
        _qwen_routed_pipelined[mxfp4](
            partials,
            expert_in,
            tile_out,
            token_expert_order,
            esi,
            eid,
            w_gate_up,
            w_down,
            gu_e_bytes,
            up_bytes,
            dn_e_bytes,
            shared_tiles,
            sh_m,
            tiles - shared_tiles,
            hidden,
            moe_dim,
            rows,
            cores,
        )


# ===----------------------------------------------------------------------=== #
# Route: top-k of every row, the shared gate's logit, the sort by expert.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def qwen_route_rows_body[
    num_cores: Int, TOP_K: Int
](
    router_idx: I32Ptr,
    router_weight: F16Ptr,
    scores: F16Ptr,
    rows: Int,
    E: Int,
):
    """Top-k and softmax of every row's logits (`moe_layer.mojo::
    _route_phase`'s per-row step: `_topk_row`, `_softmax_top_k`), each core a
    slice of the rows in units of `_ROW_GROUP`."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var groups = split_range(
        Int(npu_core_idx()), ceildiv(rows, _ROW_GROUP), cores
    )
    var first = groups[0] * _ROW_GROUP
    var last = min(groups[1] * _ROW_GROUP, rows)
    if last <= first:
        return
    var chunk = min(_ROUTER_CHUNK_ROWS, last - first)
    comptime width = simd_width_of[
        DType.float16, target=default_qaic_accelerator()
    ]()

    var vtcm = VTCMAllocator()
    var sc = vtcm.alloc(_vtcm(chunk * E * 2)).unsafe_bitcast[Float16]()
    var mine = vtcm.alloc(NUM_COMPUTE_THREADS * 2 * HVX_VECTOR_SIZE)
    var vals = mine.unsafe_offset(tid * 2 * HVX_VECTOR_SIZE).unsafe_bitcast[
        Float16
    ]()
    var vidx = mine.unsafe_offset(
        tid * 2 * HVX_VECTOR_SIZE + HVX_VECTOR_SIZE
    ).unsafe_bitcast[Int32]()
    var idx = vtcm.alloc(_vtcm(chunk * TOP_K * 4)).unsafe_bitcast[Int32]()
    var w = vtcm.alloc(_vtcm(chunk * TOP_K * 2)).unsafe_bitcast[Float16]()

    var r0 = first
    while r0 < last:
        var n = min(chunk, last - r0)
        if tid == 0:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    scores.unsafe_offset(r0 * E).unsafe_bitcast[UInt8](),
                    n * E * 2,
                    sc.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_hvx_threads(UInt32(tid))
        for r in range(tid, n, NUM_COMPUTE_THREADS):
            # `_topk_row` masks each pick in its input row, which is this
            # thread's alone.
            _topk_row[DType.float16, width](
                sc.unsafe_offset(r * E), vals, vidx, E, TOP_K
            )
            _softmax_top_k[TOP_K](w.unsafe_offset(r * TOP_K), vals)
            for k in range(TOP_K):
                idx[r * TOP_K + k] = vidx[k]
        sync_hvx_threads(UInt32(tid))
        if tid == 0:
            var h_idx = DMAOps.submit_linear_copy(
                UInt32(0),
                idx.unsafe_bitcast[UInt8](),
                n * TOP_K * 4,
                router_idx.unsafe_offset(r0 * TOP_K).unsafe_bitcast[UInt8](),
                0,
            )
            var h_w = DMAOps.submit_linear_copy(
                UInt32(0),
                w.unsafe_bitcast[UInt8](),
                n * TOP_K * 2,
                router_weight.unsafe_offset(r0 * TOP_K).unsafe_bitcast[UInt8](),
                0,
            )
            _ = DMAOps.wait(h_idx)
            _ = DMAOps.wait(h_w)
        sync_hvx_threads(UInt32(tid))
        r0 += n


@inline(.never)
def qwen_scale_body[
    num_cores: Int
](sh_scale: F16Ptr, x: F16Ptr, w_scale: F16Ptr, rows: Int, hidden: Int):
    """`sh_scale[t] = x[t] . w_scale` rounded to fp16: the shared expert's raw
    gate logit, an fp16 dot with fp32 accumulation as `moe_layer.mojo`'s GEMV
    takes it."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var units = ceildiv(rows, 32)
    var groups = split_range(Int(npu_core_idx()), units, cores)
    var first = groups[0] * 32
    var last = min(groups[1] * 32, rows)
    if last <= first:
        return
    var count = last - first
    var k_pad = align_up(hidden, _VEC_W)
    var row_bytes = _vtcm(k_pad * 2)

    var vtcm = VTCMAllocator()
    var w_v = vtcm.alloc(row_bytes).unsafe_bitcast[Float16]()
    var x_all = vtcm.alloc(NUM_COMPUTE_THREADS * row_bytes)
    var x_v = x_all.unsafe_offset(tid * row_bytes).unsafe_bitcast[Float16]()
    var o_v = vtcm.alloc(_vtcm(ceildiv(units, cores) * 32 * 2)).unsafe_bitcast[
        Float16
    ]()

    # Pad lanes of both operands stay zero: only the first `hidden` lanes of
    # a row are ever overwritten.
    _zero_f16(x_v, k_pad)
    if tid == 0:
        _zero_f16(w_v, k_pad)
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(0),
                w_scale.unsafe_bitcast[UInt8](),
                UInt32(hidden * 2),
                w_v.unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )
    sync_hvx_threads(UInt32(tid))
    for r in range(tid, count, NUM_COMPUTE_THREADS):
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(tid),
                x.unsafe_offset((first + r) * hidden).unsafe_bitcast[UInt8](),
                UInt32(hidden * 2),
                x_v.unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )
        var acc = SIMD[DType.float32, _VEC_W](0)
        for off in range(0, k_pad, _VEC_W):
            acc = fmac_sf_hf[DType.float16, _VEC_W](
                acc,
                x_v.unsafe_load[width=_VEC_W](off),
                w_v.unsafe_load[width=_VEC_W](off),
            )
        o_v[r] = reduce_add(acc)[0].cast[DType.float16]()
    sync_hvx_threads(UInt32(tid))
    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear(
                UInt32(0),
                o_v.unsafe_bitcast[UInt8](),
                UInt32(count * 2),
                sh_scale.unsafe_offset(first).unsafe_bitcast[UInt8](),
                True,
                0,
            )
        )


@inline(.never)
def qwen_sort_gather_body[
    num_cores: Int, TOP_K: Int
](
    expert_start_indices: U32Ptr,
    expert_ids: I32Ptr,
    restore_token_order: U32Ptr,
    token_expert_order: U32Ptr,
    expert_in: F16Ptr,
    router_idx: I32Ptr,
    x: F16Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
):
    """Every core sorts the `rows * TOP_K` slots by expert in its VTCM
    (`moe.create.indices`'s counting sort), core 0 writes the routing tables
    out."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var nsp_id = Int(npu_core_idx())
    var cores = min(num_cores, Int(npu_num_cores()))
    var total = rows * TOP_K

    var vtcm = VTCMAllocator()
    var idx = vtcm.alloc(_vtcm(total * 4)).unsafe_bitcast[Int32]()
    var restore = vtcm.alloc(_vtcm(total * 4)).unsafe_bitcast[UInt32]()
    var teo = vtcm.alloc(_vtcm(total * 4)).unsafe_bitcast[UInt32]()
    var esi = vtcm.alloc(_vtcm((E + 1) * 4)).unsafe_bitcast[UInt32]()
    var eid = vtcm.alloc(_vtcm((E + 1) * 4)).unsafe_bitcast[Int32]()
    var cursor = vtcm.alloc(_vtcm((E + 1) * 4)).unsafe_bitcast[UInt32]()
    var usage = vtcm.alloc(_vtcm(2 * 4)).unsafe_bitcast[UInt32]()

    if tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(0),
                router_idx.unsafe_bitcast[UInt8](),
                total * 4,
                idx.unsafe_bitcast[UInt8](),
                0,
            )
        )
    sync_hvx_threads(UInt32(tid))
    if tid == 0:
        _counting_sort(teo, esi, restore, eid, usage, cursor, idx, total, E)
    sync_hvx_threads(UInt32(tid))

    # Core 0's tables are read only after the caller's global barrier, so
    # their stores drain under this thread's share of the gather and are
    # waited at the end (the gather reads `teo` too and writes no VTCM).
    var tables = nsp_id == 0 and tid == 0
    var h_teo: UInt32 = 0
    var h_restore: UInt32 = 0
    var h_esi: UInt32 = 0
    var h_eid: UInt32 = 0
    if tables:
        h_teo = DMAOps.submit_linear_copy(
            UInt32(0),
            teo.unsafe_bitcast[UInt8](),
            total * 4,
            token_expert_order.unsafe_bitcast[UInt8](),
            0,
        )
        h_restore = DMAOps.submit_linear_copy(
            UInt32(0),
            restore.unsafe_bitcast[UInt8](),
            total * 4,
            restore_token_order.unsafe_bitcast[UInt8](),
            0,
        )
        h_esi = DMAOps.submit_linear_copy(
            UInt32(0),
            esi.unsafe_bitcast[UInt8](),
            (E + 1) * 4,
            expert_start_indices.unsafe_bitcast[UInt8](),
            0,
        )
        h_eid = DMAOps.submit_linear_copy(
            UInt32(0),
            eid.unsafe_bitcast[UInt8](),
            E * 4,
            expert_ids.unsafe_bitcast[UInt8](),
            0,
        )

    var stride = cores * NUM_COMPUTE_THREADS
    var p0 = nsp_id + cores * tid
    while p0 < total:
        var handles = StaticTuple[UInt32, _GATHER_DEPTH]()
        comptime for j in range(_GATHER_DEPTH):
            var p = p0 + j * stride
            if p < total:
                handles[j] = DMAOps.submit_linear(
                    UInt32(tid),
                    x.unsafe_offset(
                        (Int(teo[p]) // TOP_K) * hidden
                    ).unsafe_bitcast[UInt8](),
                    UInt32(hidden * 2),
                    expert_in.unsafe_offset(p * hidden).unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
        comptime for j in range(_GATHER_DEPTH):
            if p0 + j * stride < total:
                _ = DMAOps.wait(handles[j])
        p0 += _GATHER_DEPTH * stride
    if tables:
        _ = DMAOps.wait(h_teo)
        _ = DMAOps.wait(h_restore)
        _ = DMAOps.wait(h_esi)
        _ = DMAOps.wait(h_eid)


# ===----------------------------------------------------------------------=== #
# Combine (no shared add: `qwen_shared_add_body` adds the shared expert next).
# ===----------------------------------------------------------------------=== #


@inline(.never)
def qwen_moe_combine_body[
    num_cores: Int, TOP_K: Int
](
    routed: F16Ptr,
    partials: F16Ptr,
    router_weight: F16Ptr,
    rows: Int,
    hidden: Int,
):
    """`routed[t] = sum_k w[t, k] * partials[t * TOP_K + k]` with `partials` in
    token order (the FFN's token-order write-back): each token
    block's `TOP_K` partial rows are contiguous and full width."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    comptime BLOCK: Int = 64
    var blocks = ceildiv(rows, BLOCK)
    var run = split_range(Int(npu_core_idx()), blocks, cores)
    if run[1] <= run[0]:
        return

    var vtcm = VTCMAllocator()
    var p_v = vtcm.alloc(_vtcm(BLOCK * TOP_K * hidden * 2)).unsafe_bitcast[
        Float16
    ]()
    var o_v = vtcm.alloc(_vtcm(BLOCK * hidden * 2)).unsafe_bitcast[Float16]()
    var w_v = vtcm.alloc(_vtcm(BLOCK * TOP_K * 2)).unsafe_bitcast[Float16]()

    var b0 = run[0]
    while b0 < run[1]:
        var n = min(BLOCK, rows - b0 * BLOCK)
        var slots = n * TOP_K
        if tid == 0:
            var h_p = DMAOps.submit_linear_copy(
                UInt32(0),
                partials.unsafe_offset(
                    b0 * BLOCK * TOP_K * hidden
                ).unsafe_bitcast[UInt8](),
                slots * hidden * 2,
                p_v.unsafe_bitcast[UInt8](),
                0,
            )
            var h_w = DMAOps.submit_linear_copy(
                UInt32(0),
                router_weight.unsafe_offset(b0 * BLOCK * TOP_K).unsafe_bitcast[
                    UInt8
                ](),
                slots * 2,
                w_v.unsafe_bitcast[UInt8](),
                0,
            )
            _ = DMAOps.wait(h_p)
            _ = DMAOps.wait(h_w)
        sync_hvx_threads(UInt32(tid))

        var rows_run = split_range(tid, n, NUM_COMPUTE_THREADS)
        for t in range(rows_run[0], rows_run[1]):
            var w_row = StaticTuple[SIMD[DType.float32, _SUM_LANES], TOP_K]()
            comptime for k in range(TOP_K):
                w_row[k] = SIMD[DType.float32, _SUM_LANES](
                    Float32(w_v[t * TOP_K + k])
                )
            for c in range(0, hidden, _SUM_LANES):
                var sum = SIMD[DType.float32, _SUM_LANES](0)
                comptime for k in range(TOP_K):
                    sum = (
                        sum
                        + w_row[k]
                        * p_v.unsafe_offset((t * TOP_K + k) * hidden)
                        .unsafe_load[width=_SUM_LANES](c)
                        .cast[DType.float32]()
                    )
                o_v.unsafe_offset(t * hidden).unsafe_store[width=_SUM_LANES](
                    c, sum.cast[DType.float16]()
                )
        sync_hvx_threads(UInt32(tid))
        if tid == 0:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    o_v.unsafe_bitcast[UInt8](),
                    n * hidden * 2,
                    routed.unsafe_offset(b0 * BLOCK * hidden).unsafe_bitcast[
                        UInt8
                    ](),
                    0,
                )
            )
        sync_hvx_threads(UInt32(tid))
        b0 += 1


@inline(.never)
def qwen_shared_add_body[
    num_cores: Int
](
    output: F16Ptr,
    routed: F16Ptr,
    sh_down: F16Ptr,
    sh_scale: F16Ptr,
    rows: Int,
    hidden: Int,
):
    """`output[t] = routed[t] + sigmoid(sh_scale[t]) * sh_down[t]`, each step
    rounded to fp16 as `moe_layer.mojo::_shared_down_rows` rounds it (the
    logit's sigmoid in fp32 first)."""
    var tid = Int(npu_thread_idx())
    if tid >= NUM_COMPUTE_THREADS:
        return
    var cores = min(num_cores, Int(npu_num_cores()))
    var run = split_range(Int(npu_core_idx()), rows, cores)
    if run[1] <= run[0]:
        return
    comptime BLOCK_ROWS: Int = 16
    var vtcm = VTCMAllocator()
    var r_v = vtcm.alloc(_vtcm(BLOCK_ROWS * hidden * 2)).unsafe_bitcast[
        Float16
    ]()
    var d_v = vtcm.alloc(_vtcm(BLOCK_ROWS * hidden * 2)).unsafe_bitcast[
        Float16
    ]()
    var s_v = vtcm.alloc(_vtcm(BLOCK_ROWS * 2)).unsafe_bitcast[Float16]()

    var r0 = run[0]
    while r0 < run[1]:
        var n = min(BLOCK_ROWS, run[1] - r0)
        if tid == 0:
            var h_r = DMAOps.submit_linear_copy(
                UInt32(0),
                routed.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
                n * hidden * 2,
                r_v.unsafe_bitcast[UInt8](),
                0,
            )
            var h_d = DMAOps.submit_linear_copy(
                UInt32(0),
                sh_down.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
                n * hidden * 2,
                d_v.unsafe_bitcast[UInt8](),
                0,
            )
            var h_s = DMAOps.submit_linear_copy(
                UInt32(0),
                sh_scale.unsafe_offset(r0).unsafe_bitcast[UInt8](),
                n * 2,
                s_v.unsafe_bitcast[UInt8](),
                0,
            )
            _ = DMAOps.wait(h_r)
            _ = DMAOps.wait(h_d)
            _ = DMAOps.wait(h_s)
        sync_hvx_threads(UInt32(tid))
        for r in range(tid, n, NUM_COMPUTE_THREADS):
            var z = Float32(s_v[r])
            var ez = exp(-abs(z))
            var sig = Float32(1.0) / (1 + ez) if z >= 0 else ez / (1 + ez)
            var gate = SIMD[DType.float32, _SUM_LANES](
                Float32(sig.cast[DType.float16]())
            )
            for c in range(0, hidden, _SUM_LANES):
                var down = d_v.unsafe_load[width=_SUM_LANES](r * hidden + c)
                var shared = (gate * down.cast[DType.float32]()).cast[
                    DType.float16
                ]()
                var base = r_v.unsafe_load[width=_SUM_LANES](r * hidden + c)
                r_v.unsafe_store[width=_SUM_LANES](
                    r * hidden + c,
                    (
                        base.cast[DType.float32]()
                        + shared.cast[DType.float32]()
                    ).cast[DType.float16](),
                )
        sync_hvx_threads(UInt32(tid))
        if tid == 0:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(0),
                    r_v.unsafe_bitcast[UInt8](),
                    n * hidden * 2,
                    output.unsafe_offset(r0 * hidden).unsafe_bitcast[UInt8](),
                    0,
                )
            )
        sync_hvx_threads(UInt32(tid))
        r0 += n


# ===----------------------------------------------------------------------=== #
# The whole feed-forward, chunked.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def qwen4_exp_moe_prefill_body[
    num_cores: Int,
    TOP_K: Int,
    stop_after: Int = 6,
    mxfp4: Bool = False,
    shared_mx8: Bool = False,
](
    output: F16Ptr,
    arena: U8Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    w_sh_gate: F16Ptr,
    w_sh_up: F16Ptr,
    w_sh_down: F16Ptr,
    w_sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    routed_pipe: Bool = False,
):
    """One device's MoE partial `output [rows, hidden]` for any `rows` up to
    `MAX_FORWARD_TOKENS`, before the decoder's allreduce: the module
    docstring's stages, over chunks of `PREFILL_ROWS` rows."""
    var r0 = 0
    while r0 < rows:
        var n = min(MOE_PREFILL_ROWS, rows - r0)
        var s = QwenMoePrefillScratch(n, E, TOP_K, hidden, moe_dim, shared_dim)
        var x_c = x.unsafe_offset(r0 * hidden)
        var out_c = output.unsafe_offset(r0 * hidden)

        var scores = region[Float16](arena, s.scores)
        var sh_act = region[Float16](arena, s.sh_act)
        var sh_down = region[Float16](arena, s.sh_down)
        var sh_scale = region[Float16](arena, s.sh_scale)
        var router_idx = region[Int32](arena, s.router_idx)
        var router_weight = region[Float16](arena, s.router_weight)
        var expert_start = region[UInt32](arena, s.expert_start)
        var expert_ids = region[Int32](arena, s.expert_ids)
        var restore = region[UInt32](arena, s.restore)
        var token_order = region[UInt32](arena, s.token_order)
        var expert_in = region[Float16](arena, s.expert_in)
        var act = region[Float16](arena, s.act)
        var partials = region[Float16](arena, s.partials)
        var tile_out = region[Float16](arena, s.tile_out)
        var routed = region[Float16](arena, s.routed)

        _qwen_gemm_cores[num_cores](
            scores.unsafe_bitcast[UInt8](),
            x_c.unsafe_bitcast[UInt8](),
            router_w.unsafe_bitcast[UInt8](),
            n,
            hidden,
            E,
        )
        global_barrier[num_cores]()
        qwen_route_rows_body[num_cores, TOP_K](
            router_idx, router_weight, scores, n, E
        )
        qwen_scale_body[num_cores](sh_scale, x_c, w_sh_scale, n, hidden)
        global_barrier[num_cores]()
        comptime if stop_after >= 3:  # debug timing (`ar_stage` = 10 + stage)
            qwen_sort_gather_body[num_cores, TOP_K](
                expert_start,
                expert_ids,
                restore,
                token_order,
                expert_in,
                router_idx,
                x_c,
                n,
                hidden,
                E,
            )
        global_barrier[num_cores]()
        comptime if stop_after >= 4:  # debug timing (`ar_stage` = 10 + stage)
            qwen_prefill_ffn_body[
                num_cores, mxfp4=mxfp4, shared_mx8=shared_mx8
            ](
                sh_down,
                partials,
                sh_act,
                act,
                x_c,
                expert_in,
                expert_start,
                expert_ids,
                token_order,
                tile_out,
                w_sh_gate,
                w_sh_up,
                w_sh_down,
                w_gate_up,
                w_down,
                E,
                hidden,
                moe_dim,
                shared_dim,
                n,
                routed_pipe,
            )
        global_barrier[num_cores]()
        comptime if stop_after >= 5:  # debug timing (`ar_stage` = 10 + stage)
            qwen_moe_combine_body[num_cores, TOP_K](
                routed, partials, router_weight, n, hidden
            )
        global_barrier[num_cores]()
        comptime if stop_after >= 6:  # debug timing (`ar_stage` = 10 + stage)
            qwen_shared_add_body[num_cores](
                out_c, routed, sh_down, sh_scale, n, hidden
            )
        global_barrier[num_cores]()
        r0 += n


# ===----------------------------------------------------------------------=== #
# The FFN Mega arm: tile words, the sort without the gather, the body.
# ===----------------------------------------------------------------------=== #


def _pack_tile(t: FFNTileShape) -> Tuple[Int, Int]:
    """Two launch words of a tile point: `(mc, kc1, nc1, nc2)` in units of 32
    and `(arb in units of 32, a_stages, bd_slots, hmx_strips)`, a byte each."""
    var w0 = (
        (t.mc // 32)
        | ((t.kc1 // 32) << 8)
        | ((t.nc1 // 32) << 16)
        | ((t.nc2 // 32) << 24)
    )
    var w1 = (
        (t.arb // 32)
        | (t.a_stages << 8)
        | (t.bd_slots << 16)
        | (t.hmx_strips << 24)
    )
    return (w0, w1)


def _widest_nc1(tile: FFNTileShape, hidden: Int) -> FFNTileShape:
    """`tile` with the widest gate|up pass that fits VTCM: the kernel skips a
    pad-only pass, so the fewest passes wins. `ffn_find_tile` keeps its padded
    width cost so the tile points of its other callers do not change."""
    var t = tile
    var nc1 = tile.leg()
    while nc1 > tile.nc1:
        t.nc1 = nc1
        if tile.leg() % nc1 == 0 and FFNArena(t, hidden).fits():
            return t
        nc1 -= 32
    return tile


def qwen_mega_plan(
    hidden: Int,
    moe_dim: Int,
    shared_dim: Int,
    top_k: Int,
    rows: Int,
    mxfp4: Bool,
) raises -> StaticTuple[Int, 4]:
    """The four launch words of `qwen4_exp_moe_prefill_mega_body`: words 0-1
    the routed tile (`ffn_select_tile` over `top_k * rows` slots), 2-3 the
    shared one, each widened by `_widest_nc1` on top of `ffn_select_tile`."""
    var n = min(rows, MOE_PREFILL_MEGA_ROWS)
    var routed = _widest_nc1(
        ffn_select_tile(hidden, moe_dim, n * top_k, True, mxfp4=mxfp4), hidden
    )
    var shared = _widest_nc1(
        ffn_select_tile(
            hidden, shared_dim, n, True, mc_cap=_MEGA_SHARED_MC, mxfp8=True
        ),
        hidden,
    )
    var words = StaticTuple[Int, 4](fill=0)
    var r = _pack_tile(routed)
    var sh = _pack_tile(shared)
    words[0] = r[0]
    words[1] = r[1]
    words[2] = sh[0]
    words[3] = sh[1]
    return words


@inline(.always)
def _unpack_tile(
    w0: Int, w1: Int, moe_dim: Int, mxfp4: Bool, mxfp8: Bool
) -> FFNTileShape:
    """The tile point `_pack_tile` packed, over an MX grid of the width
    `mxfp4` / `mxfp8` name (neither: MXFP6)."""
    return FFNTileShape(
        mc=(w0 & 0xFF) * 32,
        kc1=((w0 >> 8) & 0xFF) * 32,
        nc1=((w0 >> 16) & 0xFF) * 32,
        nc2=((w0 >> 24) & 0xFF) * 32,
        ncg=align_up(moe_dim, 64),
        ncgu=2 * align_up(moe_dim, 32),
        arb=(w1 & 0xFF) * 32,
        a_stages=(w1 >> 8) & 0xFF,
        bd_slots=(w1 >> 16) & 0xFF,
        hmx_strips=(w1 >> 24) & 0xFF,
        mxfp6=True,
        mxfp4=mxfp4,
        mxfp8=mxfp8,
    )


@inline(.never)
def qwen_sort_body[
    num_cores: Int, TOP_K: Int
](
    expert_start_indices: U32Ptr,
    expert_ids: I32Ptr,
    restore_token_order: U32Ptr,
    token_expert_order: U32Ptr,
    sh_starts: U32Ptr,
    sh_ids: I32Ptr,
    router_idx: I32Ptr,
    counts: U32Ptr,
    rows: Int,
    E: Int,
):
    """`qwen_sort_gather_body` without its expert-order row gather: the `rows *
    TOP_K` slots are counting-sorted by expert, split over every HVX thread
    of every core (the GLM KDA prefill distribution)."""
    var tid = Int(npu_thread_idx())
    var is_worker = tid < NUM_COMPUTE_THREADS
    var nsp_id = Int(npu_core_idx())
    var cores = min(num_cores, Int(npu_num_cores()))
    var workers = cores * NUM_COMPUTE_THREADS
    var worker = nsp_id * NUM_COMPUTE_THREADS + tid
    var e_pad = _sort_counts_stride(E)
    var groups = ceildiv(rows, _ROW_GROUP)
    var mine = split_range(worker, groups, workers)
    var t0 = min(mine[0] * _ROW_GROUP, rows)
    var t1 = min(mine[1] * _ROW_GROUP, rows)
    var n = (t1 - t0) * TOP_K
    var most = ceildiv(groups, workers) * _ROW_GROUP * TOP_K

    var vtcm = VTCMAllocator()
    var lane = tid if is_worker else 0
    var idx_stride = _vtcm(max(1, most) * 4)
    var cursor_stride = _vtcm(e_pad * 4)
    var idx_all = vtcm.alloc(NUM_COMPUTE_THREADS * idx_stride)
    var pos_all = vtcm.alloc(NUM_COMPUTE_THREADS * idx_stride)
    var cursors = vtcm.alloc(NUM_COMPUTE_THREADS * cursor_stride)
    var idx = idx_all.unsafe_offset(lane * idx_stride).unsafe_bitcast[Int32]()
    var pos = pos_all.unsafe_offset(lane * idx_stride).unsafe_bitcast[UInt32]()
    var cursor = cursors.unsafe_offset(lane * cursor_stride).unsafe_bitcast[
        UInt32
    ]()
    var esi = vtcm.alloc(_vtcm(e_pad * 4)).unsafe_bitcast[UInt32]()
    var eid = vtcm.alloc(_vtcm(e_pad * 4)).unsafe_bitcast[Int32]()
    var all_counts = vtcm.alloc(_vtcm(workers * e_pad * 4)).unsafe_bitcast[
        UInt32
    ]()
    var sh_tab = vtcm.alloc(_vtcm(4 * 4)).unsafe_bitcast[UInt32]()

    # Every worker owns a run of whole rows. It counts its slots per expert
    # into its slice of the DDR counts table.
    if is_worker:
        if n > 0:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    UInt32(tid),
                    router_idx.unsafe_offset(t0 * TOP_K).unsafe_bitcast[
                        UInt8
                    ](),
                    n * 4,
                    idx.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        for e in range(e_pad):
            cursor.unsafe_store(e, UInt32(0))
        for i in range(n):
            var e = Int(idx.unsafe_load(i))
            cursor.unsafe_store(e, cursor.unsafe_load(e) + UInt32(1))
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(tid),
                cursor.unsafe_bitcast[UInt8](),
                e_pad * 4,
                counts.unsafe_offset(worker * e_pad).unsafe_bitcast[UInt8](),
                0,
            )
        )
    # Every worker's counts are in DDR; core 0 builds the expert prefix and
    # every worker builds the prefix before its own run from the same table.
    global_barrier[num_cores]()

    var h_esi: UInt32 = 0
    var h_eid: UInt32 = 0
    var h_sh_starts: UInt32 = 0
    var h_sh_ids: UInt32 = 0
    if nsp_id == 0 and tid == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(0),
                counts.unsafe_bitcast[UInt8](),
                workers * e_pad * 4,
                all_counts.unsafe_bitcast[UInt8](),
                0,
            )
        )
        for j in range(0, e_pad, _COUNT_LANES):
            var sum = SIMD[DType.uint32, _COUNT_LANES](0)
            for w in range(workers):
                sum += all_counts.unsafe_load[width=_COUNT_LANES](w * e_pad + j)
            esi.unsafe_store[width=_COUNT_LANES](j, sum)
            eid.unsafe_store[width=_COUNT_LANES](
                j, iota[DType.int32, _COUNT_LANES]() + Int32(j)
            )
        _syncht()
        var start: UInt32 = 0
        for e in range(E):
            var c = esi.unsafe_load(e)
            esi.unsafe_store(e, start)
            start += c
        esi.unsafe_store(E, start)
        _syncht()
        sh_tab[0] = UInt32(0)
        sh_tab[1] = UInt32(rows)
        sh_tab[2] = UInt32(0)
        h_esi = DMAOps.submit_linear_copy(
            UInt32(0),
            esi.unsafe_bitcast[UInt8](),
            (E + 1) * 4,
            expert_start_indices.unsafe_bitcast[UInt8](),
            0,
        )
        h_eid = DMAOps.submit_linear_copy(
            UInt32(0),
            eid.unsafe_bitcast[UInt8](),
            E * 4,
            expert_ids.unsafe_bitcast[UInt8](),
            0,
        )
        h_sh_starts = DMAOps.submit_linear_copy(
            UInt32(0),
            sh_tab.unsafe_bitcast[UInt8](),
            2 * 4,
            sh_starts.unsafe_bitcast[UInt8](),
            0,
        )
        h_sh_ids = DMAOps.submit_linear_copy(
            UInt32(0),
            sh_tab.unsafe_offset(2).unsafe_bitcast[UInt8](),
            4,
            sh_ids.unsafe_bitcast[UInt8](),
            0,
        )
        # The expert prefix must be visible to every worker's placement.
        _ = DMAOps.wait(h_esi)
    global_barrier[num_cores]()
    if not is_worker:
        return

    # The worker's start is the expert prefix plus every earlier worker's
    # count for that expert.
    for j in range(0, e_pad, _COUNT_LANES):
        var before = expert_start_indices.unsafe_load[width=_COUNT_LANES](j)
        for w in range(worker):
            before += counts.unsafe_load[width=_COUNT_LANES](w * e_pad + j)
        cursor.unsafe_store[width=_COUNT_LANES](j, before)
    _syncht()
    for i in range(n):
        var e = Int(idx.unsafe_load(i))
        var p = cursor.unsafe_load(e)
        cursor.unsafe_store(e, p + UInt32(1))
        pos.unsafe_store(i, p)
        token_expert_order.unsafe_store(Int(p), UInt32(t0 * TOP_K + i))
    _syncht()
    var h_restore: UInt32 = 0
    if n > 0:
        h_restore = DMAOps.submit_linear_copy(
            UInt32(tid),
            pos.unsafe_bitcast[UInt8](),
            n * 4,
            restore_token_order.unsafe_offset(t0 * TOP_K).unsafe_bitcast[
                UInt8
            ](),
            0,
        )
        _ = DMAOps.wait(h_restore)
    if nsp_id == 0 and tid == 0:
        _ = DMAOps.wait(h_eid)
        _ = DMAOps.wait(h_sh_starts)
        _ = DMAOps.wait(h_sh_ids)
    _syncht()


def _qwen_mega_ffn[
    num_cores: Int, TOP_K: Int, mxfp4: Bool
](
    routed: F16Ptr,
    partials: F16Ptr,
    sh_down: F16Ptr,
    x: F16Ptr,
    router_weight: F16Ptr,
    expert_start: U32Ptr,
    expert_ids: I32Ptr,
    restore: U32Ptr,
    token_order: U32Ptr,
    sh_starts: U32Ptr,
    sh_ids: I32Ptr,
    w_sh_gate_up: U8Ptr,
    w_sh_down: U8Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    E: Int,
    hidden: Int,
    moe_dim: Int,
    shared_dim: Int,
    rows: Int,
    plan: StaticTuple[Int, 4],
    roles: Bool = False,
):
    """The two calls of `ffn_mega_kernel` of one pass of `rows` tokens: the
    shared expert (one slot `[0, rows]` of the expert table over the MXFP8
    `moe_shared_gu8` / `moe_shared_dn8` grids, no combine."""
    comptime act = get_ffn_activation["silu"]
    comptime CHUNK_BYTES = (
        Int(MXFP4_NUM_BYTES_PER_CHUNK) if mxfp4 else Int(
            MXFP6_NUM_BYTES_PER_CHUNK
        )
    )
    var cores = min(num_cores, Int(npu_num_cores()))

    var shared = _unpack_tile(plan[2], plan[3], shared_dim, False, True)
    ffn_mega_kernel[
        DType.float16,
        1,
        FUSE_COMBINE=False,
        TOP_K=1,
        B_MXFP6=True,
        A_LOAD=FFN_A_LOAD_PERMUTED,
        NUM_SPLIT=1,
        act=act,
        B_MXFP4=False,
        B_MXFP8=True,
    ](
        x.unsafe_bitcast[UInt8](),
        w_sh_gate_up,
        w_sh_down,
        sh_down.unsafe_bitcast[UInt8](),
        sh_starts,
        sh_ids,
        1,
        hidden,
        shared_dim,
        shared.mc,
        shared.kc1,
        shared.nc2,
        shared.ncg,
        shared.ncgu,
        shared.nc1,
        shared.arb,
        shared.a_stages,
        shared.bd_slots,
        shared.hmx_strips,
        0,
        0,
        cores,
        partials.unsafe_bitcast[UInt8](),
        router_weight,
        restore,
        0,
        0,
        0,
        token_order,
        0,
        0,
        roles,
    )

    var tile = _unpack_tile(plan[0], plan[1], moe_dim, mxfp4, False)
    var pb = ffn_combine_plan_dims[TOP_K](
        rows,
        hidden,
        cores,
        FFN_VTCM_BUDGET - FFNArena(tile, hidden).off_a_cr,
    )
    var leg = align_up(moe_dim, _TILE_ROWS)
    var gu_stride = (
        ceildiv(2 * leg, _TILE_ROWS) * ceildiv(hidden, _CHUNK_K) * CHUNK_BYTES
    )
    var dn_stride = (
        ceildiv(hidden, _TILE_ROWS) * ceildiv(moe_dim, _CHUNK_K) * CHUNK_BYTES
    )
    ffn_mega_kernel[
        DType.float16,
        1,
        FUSE_COMBINE=True,
        TOP_K=TOP_K,
        B_MXFP6=True,
        A_LOAD=FFN_A_LOAD_GATHER_BATCH,
        NUM_SPLIT=1,
        act=act,
        B_MXFP4=mxfp4,
        B_MXFP8=False,
    ](
        x.unsafe_bitcast[UInt8](),
        w_gate_up,
        w_down,
        routed.unsafe_bitcast[UInt8](),
        expert_start,
        expert_ids,
        E,
        hidden,
        moe_dim,
        tile.mc,
        tile.kc1,
        tile.nc2,
        tile.ncg,
        tile.ncgu,
        tile.nc1,
        tile.arb,
        tile.a_stages,
        tile.bd_slots,
        tile.hmx_strips,
        gu_stride,
        dn_stride,
        cores,
        partials.unsafe_bitcast[UInt8](),
        router_weight,
        restore,
        rows,
        pb[0],
        pb[1],
        token_order,
        rows * TOP_K,
        1,
        roles,
    )


@inline(.never)
def qwen4_exp_moe_prefill_mega_body[
    num_cores: Int,
    TOP_K: Int,
    stop_after: Int = 6,
    mxfp4: Bool = False,
](
    output: F16Ptr,
    arena: U8Ptr,
    x: F16Ptr,
    router_w: F16Ptr,
    w_sh_gate_up: F16Ptr,
    w_sh_down: F16Ptr,
    w_sh_scale: F16Ptr,
    w_gate_up: U8Ptr,
    w_down: U8Ptr,
    rows: Int,
    hidden: Int,
    E: Int,
    moe_dim: Int,
    shared_dim: Int,
    plan0: Int,
    plan1: Int,
    plan2: Int,
    plan3: Int,
    roles: Bool = False,
):
    """One device's MoE partial `output [rows, hidden]` before the decoder's
    allreduce, on the FFN Mega HMX arm (MOE_PREFILL_DESIGN rev 2, B0): the
    router GEMM, `qwen_route_rows_body`."""
    var plan = StaticTuple[Int, 4](fill=0)
    plan[0] = plan0
    plan[1] = plan1
    plan[2] = plan2
    plan[3] = plan3
    var r0 = 0
    while r0 < rows:
        var n = min(MOE_PREFILL_MEGA_ROWS, rows - r0)
        var s = QwenMegaScratch(n, E, TOP_K, hidden)
        var x_c = x.unsafe_offset(r0 * hidden)
        var out_c = output.unsafe_offset(r0 * hidden)

        var scores = region[Float16](arena, s.scores)
        var sh_down = region[Float16](arena, s.sh_down)
        var sh_scale = region[Float16](arena, s.sh_scale)
        var router_idx = region[Int32](arena, s.router_idx)
        var router_weight = region[Float16](arena, s.router_weight)
        var expert_start = region[UInt32](arena, s.expert_start)
        var expert_ids = region[Int32](arena, s.expert_ids)
        var restore = region[UInt32](arena, s.restore)
        var token_order = region[UInt32](arena, s.token_order)
        var counts = region[UInt32](arena, s.counts)
        var sh_starts = region[UInt32](arena, s.sh_starts)
        var sh_ids = region[Int32](arena, s.sh_ids)
        var partials = region[Float16](arena, s.partials)
        var routed = region[Float16](arena, s.routed)

        _qwen_gemm_cores[num_cores](
            scores.unsafe_bitcast[UInt8](),
            x_c.unsafe_bitcast[UInt8](),
            router_w.unsafe_bitcast[UInt8](),
            n,
            hidden,
            E,
        )
        global_barrier[num_cores]()
        qwen_route_rows_body[num_cores, TOP_K](
            router_idx, router_weight, scores, n, E
        )
        qwen_scale_body[num_cores](sh_scale, x_c, w_sh_scale, n, hidden)
        global_barrier[num_cores]()
        comptime if stop_after >= 3:  # debug timing (`ar_stage` = 10 + stage)
            qwen_sort_body[num_cores, TOP_K](
                expert_start,
                expert_ids,
                restore,
                token_order,
                sh_starts,
                sh_ids,
                router_idx,
                counts,
                n,
                E,
            )
        global_barrier[num_cores]()
        comptime if stop_after >= 4:  # debug timing (`ar_stage` = 10 + stage)
            _qwen_mega_ffn[num_cores, TOP_K, mxfp4](
                routed,
                partials,
                sh_down,
                x_c,
                router_weight,
                expert_start,
                expert_ids,
                restore,
                token_order,
                sh_starts,
                sh_ids,
                w_sh_gate_up.unsafe_bitcast[UInt8](),
                w_sh_down.unsafe_bitcast[UInt8](),
                w_gate_up,
                w_down,
                E,
                hidden,
                moe_dim,
                shared_dim,
                n,
                plan,
                roles,
            )
        global_barrier[num_cores]()
        comptime if stop_after >= 6:  # debug timing (`ar_stage` = 10 + stage)
            qwen_shared_add_body[num_cores](
                out_c, routed, sh_down, sh_scale, n, hidden
            )
        global_barrier[num_cores]()
        r0 += n
