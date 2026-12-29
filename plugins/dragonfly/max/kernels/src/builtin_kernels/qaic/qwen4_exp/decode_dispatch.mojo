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
"""HVX GEMV or HMX stage for the weight-shared stages of batched decode:
`dense_arm(stage, rows)` is the GEMV arm up to the stage's measured crossover
row count and the HMX arm above it. AI200 keeps the GEMV arm everywhere."""

from std.math import ceildiv

from qaic_max.hmx import HMX_ALIGNMENT
from qaic_max.target import (
    hmx_thread_id,
    is_aic200,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)

from ..glm53.layer_common import F16Ptr, U8Ptr, gemm_mxfp8_stage, region
from ..glm53.layer_trace import glm53_stamp
from ..matmul.device_adapter import matmul_hmx_geometry
from ..matmul.epilogue import plain_store
from ..matmul.matmul_multi import MultiSegs, matmul_hmx_multi_stage
from ..matmul.matmul_hmx import get_matmul_params_generic, spread_tiling
from ..matmul.matmul_smem_alloc import generic_batch_size
from ..matmul.matmul_universal import DragonflyMatmulUniversal
from ..utils import global_barrier
from .hc_site import (
    HcSiteScratch,
    _hc_mix_rows,
    _hc_norm_inject_rows,
    _hc_silu_stage,
)
from .vtcm_map import assert_below_resident

comptime STAGE_QKVZ: Int = 0
"""The GDN decode layer's `in_proj_qkv` / `in_proj_z` (MXFP8)."""
comptime STAGE_OUT_PROJ: Int = 1
"""The GDN decode layer's `out_proj` (MXFP8)."""
comptime STAGE_ROUTER: Int = 2
"""The MoE half's fp16 router."""
comptime STAGE_HC: Int = 3
"""The decode layer's two HC site reads (MXFP8 `W_down` and `W_up`)."""
comptime STAGE_QSA_PROJ: Int = 4
"""The QSA decode layer's q|gate, k, v and indexer projections (MXFP8)."""

comptime ARM_HVX: Int = 0
comptime ARM_HMX: Int = 1

comptime _NO_HMX: Int = 1 << 20
"""A row count no decode launch reaches: the GEMV arm everywhere."""
comptime _HVX_MAX_ROWS_AIC100_QKVZ: Int = 5
comptime _HVX_MAX_ROWS_AIC100_OUT: Int = 8
# TODO(HWONB-1518): measure the router crossover.
comptime _HVX_MAX_ROWS_AIC100_ROUTER: Int = 9
# TODO(HWONB-1518): measure the QSA four-projection crossover.
comptime _HVX_MAX_ROWS_AIC100_QSA_PROJ: Int = _HVX_MAX_ROWS_AIC100_QKVZ
"""Unmeasured: the nearest measured stage's crossover (qkvz)."""
# AI200 check: the HC read keeps the streamed GEMV arm (`_NO_HMX`) until its
# crossover is measured on the 4-core part.
comptime _HVX_MAX_ROWS_AIC100_HC: Int = 6
"""The streamed read re-streams the HC weights every 4 rows; HMX wins from 7."""

comptime HVX_GROUP_ROWS: Int = 8
"""Rows of one HVX GEMV call (`RESIDENT_MAX_ROWS`); a longer GEMV run is
several calls."""


@always_inline
def hvx_max_rows(stage: Int) -> Int:
    """Most rows the stage runs on the GEMV arm on this target."""
    comptime if is_aic200():
        return _NO_HMX
    else:
        if stage == STAGE_QKVZ:
            return _HVX_MAX_ROWS_AIC100_QKVZ
        elif stage == STAGE_OUT_PROJ:
            return _HVX_MAX_ROWS_AIC100_OUT
        elif stage == STAGE_QSA_PROJ:
            return _HVX_MAX_ROWS_AIC100_QSA_PROJ
        elif stage == STAGE_HC:
            return _HVX_MAX_ROWS_AIC100_HC
        return _HVX_MAX_ROWS_AIC100_ROUTER


@always_inline
def dense_arm(stage: Int, rows: Int) -> Int:
    """`ARM_HVX` or `ARM_HMX` for `rows` decode rows of `stage`."""
    return ARM_HVX if rows <= hvx_max_rows(stage) else ARM_HMX


@always_inline
def any_hmx_arm(rows: Int) -> Bool:
    """Whether any stage takes the HMX arm at `rows` rows."""
    return (
        dense_arm(STAGE_QKVZ, rows) == ARM_HMX
        or dense_arm(STAGE_QSA_PROJ, rows) == ARM_HMX
        or dense_arm(STAGE_OUT_PROJ, rows) == ARM_HMX
        or dense_arm(STAGE_ROUTER, rows) == ARM_HMX
        or dense_arm(STAGE_HC, rows) == ARM_HMX
    )


@always_inline
def _tile_bound(mc: Int, kc: Int, nc: Int, n_pad: Int, k_pad: Int) -> Int:
    """Upper bound of `MatmulGenericVtcm`'s bytes at tile (mc, kc, nc): the
    base reserve, A (2 buffers), B (5), the C landing pad, and one
    accumulator per batched tile and K slice."""
    var fixed = HMX_ALIGNMENT + 4 * mc * kc + 10 * kc * nc + 2 * mc * nc
    var accs = min(generic_batch_size(mc, kc, nc), ceildiv(n_pad, nc)) * max(
        ceildiv(k_pad, kc), 1
    )
    return fixed + accs * 2 * mc * nc


def hmx_mx8_stage_vtcm_bound(rows: Int, K: Int, N: Int) -> Int:
    """Upper bound of the VTCM bytes `gemm_mxfp8_stage` (shared backend) takes
    at `rows x K x N` on every core: `GDN decode` runs it below
    `RESIDENT_BASE`, so no resident slot is live under it."""
    var g = matmul_hmx_geometry[DType.float16, True](
        rows, K, N, Int(npu_num_cores())
    )
    return _tile_bound(
        Int(g.MC), Int(g.KC), Int(g.NC), Int(g.N_pad), Int(g.K_pad)
    )


def _fp16_nt_tiles[
    spread: Bool
](rows: Int, K: Int, N: Int, cores: Int) -> Tuple[Int, Int, Int]:
    """(MC, KC, NC) of `gemm_fp16_nt_cores`: the generic tiles, narrowed by
    `spread_tiling` (if `spread`) when they would leave cores idle."""
    var m_pad = ceildiv(rows, 32) * 32
    var n_pad = ceildiv(N, 32) * 32
    var k_pad = ceildiv(K, 32) * 32
    var p = get_matmul_params_generic[DType.float16](m_pad, n_pad, k_pad)
    comptime if not spread:
        return (p.MC, p.KC, p.NC)
    var t = spread_tiling[True, False](
        rows, K, N, m_pad, n_pad, p.MC, p.KC, p.NC, cores
    )
    return (t[0], p.KC, t[1])


def hmx_fp16_stage_vtcm_bound(rows: Int, K: Int, N: Int) -> Int:
    """The bound of `gemm_fp16_nt_cores[spread=True]` at `rows x K x N`."""
    var n_pad = ceildiv(N, 32) * 32
    var k_pad = ceildiv(K, 32) * 32
    var t = _fp16_nt_tiles[True](rows, K, N, Int(npu_num_cores()))
    return _tile_bound(t[0], t[1], t[2], n_pad, k_pad)


@inline(.never)
def gemm_fp16_nt_cores[
    num_cores: Int, spread: Bool = False
](C: U8Ptr, A: U8Ptr, B: U8Ptr, M: Int, K: Int, N: Int):
    """`C[M, N] = A[M, K] @ B^T` over an fp16 row-major `B[N, K]`, the output
    tiles split over every core. Every thread of every core calls it."""
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M
    var cores = min(num_cores, Int(npu_num_cores()))
    var t = _fp16_nt_tiles[spread](M, K, N, cores)
    var thread_id = UInt32(npu_thread_idx())
    DragonflyMatmulUniversal[
        DType.float16,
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
        t[0],
        t[1],
        t[2],
        cores,
        0,
        Int(npu_core_idx()),
        thread_id,
        thread_id == UInt32(hmx_thread_id()),
        plain_store(C.unsafe_bitcast[Float16](), M, N),
    )


@always_inline
def decode_hmx_mx8[
    num_cores: Int
](c: F16Ptr, a: F16Ptr, w: U8Ptr, rows: Int, K: Int, N: Int):
    """`c[rows, N] = a[rows, K] @ w^T` for an MXFP8 grid on the HMX arm (`a`
    in DDR; the store may write up to 32 padded rows past `c`), ended by a
    global barrier. Every thread of every core calls it."""
    assert_below_resident(hmx_mx8_stage_vtcm_bound(rows, K, N))
    gemm_mxfp8_stage[num_cores, False](c, a, w, rows, K, N)
    global_barrier[num_cores]()


@always_inline
def decode_hmx_router[
    num_cores: Int
](scores: F16Ptr, x: F16Ptr, w: F16Ptr, rows: Int, K: Int, E: Int):
    """`scores[rows, E] = x[rows, K] @ w[E, K]^T` on the HMX arm, ended by a
    global barrier; the store may write up to 32 padded rows past `scores`.
    Every thread of every core calls it."""
    assert_below_resident(hmx_fp16_stage_vtcm_bound(rows, K, E))
    gemm_fp16_nt_cores[num_cores, True](
        scores.unsafe_bitcast[UInt8](),
        x.unsafe_bitcast[UInt8](),
        w.unsafe_bitcast[UInt8](),
        rows,
        K,
        E,
    )
    global_barrier[num_cores]()


def hmx_qkvz_stage_vtcm_bound(rows: Int, K: Int, N: Int) -> Int:
    """Upper bound of `matmul_hmx_multi_stage`'s VTCM at `rows x K` and `N`
    summed columns: its fixed buffers (A 4, B 12, C landing 4 units) plus one
    accumulator per batched tile and K slice."""
    var g = matmul_hmx_geometry[DType.float16, True](
        rows, K, N, Int(npu_num_cores())
    )
    var mc = Int(g.MC)
    var kc = Int(g.KC)
    var nc = Int(g.NC)
    var fixed = HMX_ALIGNMENT + 4 * mc * kc + 12 * kc * nc + 4 * mc * nc
    var accs = ceildiv(Int(g.N_pad), nc) * max(ceildiv(Int(g.K_pad), kc), 1)
    return fixed + accs * 2 * mc * nc


@always_inline
def decode_hmx_qkvz[
    num_cores: Int
](
    qkv: F16Ptr,
    z: F16Ptr,
    a: F16Ptr,
    w_qkv: U8Ptr,
    w_z: U8Ptr,
    rows: Int,
    K: Int,
    n_qkv: Int,
    n_z: Int,
):
    """`qkv` and `z` from `a[rows, K]` as one HMX sweep over both MXFP8 grids,
    ended by a global barrier; every thread of every core calls it."""
    assert_below_resident(hmx_qkvz_stage_vtcm_bound(rows, K, n_qkv + n_z))
    matmul_hmx_multi_stage[num_cores, True](
        MultiSegs(
            w_qkv,
            qkv.unsafe_bitcast[UInt8](),
            n_qkv,
            1,
            w_z,
            z.unsafe_bitcast[UInt8](),
            n_z,
            1,
            w_z,
            z.unsafe_bitcast[UInt8](),
            0,
            1,
            w_z,
            z.unsafe_bitcast[UInt8](),
            0,
            1,
        ),
        a.unsafe_bitcast[UInt8](),
        rows,
        K,
    )
    global_barrier[num_cores]()


@always_inline
def decode_hmx_qsa_proj[
    num_cores: Int
](
    qg: F16Ptr,
    kp: F16Ptr,
    vp: F16Ptr,
    idx_qk: F16Ptr,
    a: F16Ptr,
    w_q: U8Ptr,
    w_k: U8Ptr,
    w_v: U8Ptr,
    w_idx: U8Ptr,
    rows: Int,
    K: Int,
    n_q: Int,
    n_k: Int,
    n_v: Int,
    n_idx: Int,
):
    """The QSA layer's four projections of `a[rows, K]` as one HMX sweep, ended
    by a global barrier; each store may write up to 32 padded rows past its
    output."""
    assert_below_resident(
        hmx_qkvz_stage_vtcm_bound(rows, K, n_q + n_k + n_v + n_idx)
    )
    matmul_hmx_multi_stage[num_cores, True](
        MultiSegs(
            w_q,
            qg.unsafe_bitcast[UInt8](),
            n_q,
            1,
            w_k,
            kp.unsafe_bitcast[UInt8](),
            n_k,
            1,
            w_v,
            vp.unsafe_bitcast[UInt8](),
            n_v,
            1,
            w_idx,
            idx_qk.unsafe_bitcast[UInt8](),
            n_idx,
            1,
        ),
        a.unsafe_bitcast[UInt8](),
        rows,
        K,
    )
    global_barrier[num_cores]()


@always_inline
def hc_read_decode_hmx[
    num_cores: Int, eps: Float32, stamp_base: Int = -1
](
    x: F16Ptr,
    inject: F16Ptr,
    hs: F16Ptr,
    norm_w: F16Ptr,
    w_down: U8Ptr,
    w_up: U8Ptr,
    w_inject: F16Ptr,
    arena: U8Ptr,
    s: HcSiteScratch,
    rows: Int,
    hidden: Int,
    hc: Int,
    lowrank: Int,
):
    """`hc_read_decode_body`'s MXFP8 read on the HMX arm: `s` holds 32 rows or
    more (padded HMX stores), `inject` whole 8-token blocks. Ends with a global
    barrier; every thread of every core calls it."""
    var width = hc * hidden
    var normed = region[Float16](arena, s.normed)
    var low = region[Float16](arena, s.lowrank)
    var up = region[Float16](arena, s.up)
    _hc_norm_inject_rows[num_cores](
        normed, inject, hs, norm_w, w_inject, rows, hidden, hc, eps, False
    )
    global_barrier[num_cores]()
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base)
    decode_hmx_mx8[num_cores](low, normed, w_down, rows, width, lowrank)
    _hc_silu_stage[num_cores](
        low, rows * lowrank, Float16(1.0) / Float16(hc), False
    )
    global_barrier[num_cores]()
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base + 1)
    decode_hmx_mx8[num_cores](up, low, w_up, rows, lowrank, width)
    comptime if stamp_base >= 0:
        glm53_stamp(stamp_base + 2)
    _hc_mix_rows[num_cores](x, up, normed, rows, hidden, hc, False)
    global_barrier[num_cores]()
