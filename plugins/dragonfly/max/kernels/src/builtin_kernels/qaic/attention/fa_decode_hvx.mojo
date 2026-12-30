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
"""FlashAttention-tiled DECODE kernel using HVX compute (no HMX).

Designed for q_len==1 GQA decode at head_dim in {64, 256, 512}. Three
properties make this the production decode kernel:

1. **Tiled kv loop with 4-stage prefetch ring** — DMA of tile N+1 overlaps
   with HVX compute of tile N. Hides DMA latency behind compute.

2. **Online softmax across tiles** — running (m, l, PV) updated per tile.
   Max is updated incrementally during scoring (no separate max-scan
   pass over the full kv).

3. **Arbitrary kv_len** — not bounded by VTCM capacity. Only one BN-tile
   of K and V is resident at a time.

**GQA-aware work distribution** — per-core work is (batch × kv_h):

  Cores are assigned contiguous head ranges; consecutive heads share kv_h
  by the chunked layout. Within a core, heads sharing a kv_h are processed
  as a GROUP. For each group on a core, K and V get loaded *once* through
  the tile-prefetch ring, and the kvi loop processes ALL group_size heads
  against each tile before advancing. This avoids re-streaming K and V
  per head — for Gemma 4 global (group_size=8) the savings are 8x DDR
  bandwidth per core vs a per-head streaming layout.

  Loop nesting (outer-to-inner):
    1. groups on this core             (1 kv_h per group, all its heads)
    2. kv tiles within group           (BN=64 kv cols, 4-stage prefetch ring)
    3. heads within group              (group_size heads sharing this tile)
    4. j (kv col) within tile          (NHVX threads split j-range)

HMX is bypassed because at q_len=1 the M-axis of the 32x32x32 cube is
M=1 (padded to 32), wasting 31/32 of every HMX op. Even Gemma 4's
group_size of 2-8 doesn't fill the cube (wastes 75-94% of M). HVX GEMV
(Q dot K[j] for each j, NHVX threads splitting j-range) sustains its
full vector throughput.
"""
from qaic_max.hmx import (
    HMX_ALIGNMENT,
)
from qaic_max.qshim import (
    qshim_udma_wait,
)
from qaic_max.vtcm import VTCMAllocator
from qaic_max.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_thread_idx,
)
from std.math import ceildiv, exp as std_exp
from std.sys import size_of

from ..softmax.reduce import reduce_add
from qaic_max.sync import sync_threads
from ..utils import fmac_sf_hf, read_cycle_counter
from qaic_max.dma import DMAOps


comptime BN_DEC: Int = 128
comptime P_STAGES_DEC: Int = 4

# tile_ts_buf layout when instrumented=True. NSP-0 T0 stamps once per kvi:
#   0: top of kvi
#   1: after DMA-wait sync
#   2: after the gi loop (score + softmax + PV for all heads in the group)
#   3: after the post-gi sync (DMA submit done)
# Diffs give dma_wait, gi_work, post_sync.
comptime DEC_TILE_STAMP_SLOTS: Int = 4
comptime DEC_MAX_PROFILED_TILES: Int = 128


def fa_decode_hvx[
    dtype: DType,
    //,
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    q_row_stride_elems: Int,
    kv_row_stride_elems: Int,
    o_row_stride_elems: Int,
    instrumented: Bool = False,
    lazy_rescale_threshold: Float32 = 5.5,
](
    q: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    k: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    v: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_len: Int,
    scale: Scalar[dtype],
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin] = Pointer[
        UInt64, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """Tiled FA decode (q_len=1, GQA-aware) on HVX."""
    comptime D = head_dim
    comptime D_VEC = D // 64
    comptime assert (
        D_VEC * 64 == D
    ), "fa_decode_hvx requires head_dim multiple of HVX width 64"
    comptime DT = size_of[Scalar[dtype]]()
    comptime group_size = n_heads // n_kv_heads
    comptime NHVX = 4
    comptime BN = BN_DEC
    comptime P_STAGES = P_STAGES_DEC
    # Cap on heads per group that any single core might hold. A core's
    # head range covers at most one full group plus a remainder, so
    # MAX_HEADS_IN_GROUP = group_size is a safe upper bound for the
    # Array sizes we need.
    comptime MAX_HEADS_PER_GROUP = group_size

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    var is_dma = thread_id == UInt32(hmx_thread_id())
    var is_hvx = not is_dma
    var tidx = Int(thread_id)

    # Chunked head distribution: each core gets a contiguous head range.
    # Because heads of the same kv_h are contiguous (h = kv_h * group_size + i),
    # consecutive heads on the same core share kv_h whenever possible.
    var h_start: Int
    var h_end: Int
    var heads_per_core, heads_remainder = divmod(n_heads, num_cores)
    h_start = core_id * heads_per_core + (
        core_id if core_id < heads_remainder else heads_remainder
    )
    h_end = h_start + heads_per_core
    if core_id < heads_remainder:
        h_end += 1
    if h_start >= n_heads:
        return

    var num_kv_tiles = ceildiv(kv_len, BN)

    # VTCM layout (per-NSP):
    #   Qp_base[MAX_HEADS_PER_GROUP] : D elements each (one row of Q per head)
    #   K_rm / V_rm[P_STAGES]        : BN * D elements each (tile ring)
    #   sp                           : BN fp32 scores for current head/tile
    #   pm_p / pl_p[head_in_group, NHVX] : NHVX fp32 per head, running max + sum
    #   pv_p[head_in_group, NHVX, D]     : NHVX * D fp32 per head, running PV
    var vtcm = VTCMAllocator[Scalar[dtype], HMX_ALIGNMENT]()
    var Qp_base = vtcm.alloc(MAX_HEADS_PER_GROUP * D)
    var K_rm_addr = Array[Int, P_STAGES](fill=Int(0))
    var V_rm_addr = Array[Int, P_STAGES](fill=Int(0))
    for _s in range(P_STAGES):
        K_rm_addr[_s] = Int(vtcm.alloc(BN * D))
    for _s in range(P_STAGES):
        V_rm_addr[_s] = Int(vtcm.alloc(BN * D))
    var sp = vtcm.alloc[Float32](BN)
    var pm_p = vtcm.alloc[Float32](MAX_HEADS_PER_GROUP * NHVX)
    var pl_p = vtcm.alloc[Float32](MAX_HEADS_PER_GROUP * NHVX)
    var pv_p = vtcm.alloc[Float32](MAX_HEADS_PER_GROUP * NHVX * D)
    var sf32 = Float32(scale)

    # ---- Walk h_start..h_end, grouping consecutive same-kv_h heads. ----
    var hg = h_start
    while hg < h_end:
        var kv_h_g = hg // group_size
        var group_first = hg
        # Advance hg while kv_h stays the same AND still in range.
        while hg < h_end and (hg // group_size) == kv_h_g:
            hg += 1
        var group_count = hg - group_first

        var k_head_ddr = k.unsafe_offset(kv_h_g * D)
        var v_head_ddr = v.unsafe_offset(kv_h_g * D)

        # ---- Load Q for all heads in the group; init prefetch ring. ----
        var K_handles = Array[UInt32, P_STAGES](fill=UInt32(0))
        var V_handles = Array[UInt32, P_STAGES](fill=UInt32(0))
        if is_dma:
            # Q DMAs (one per head). Qp_base laid out as
            # [head_in_group, D] so Q[gi] is at element offset gi * D.
            for gi in range(group_count):
                var h = group_first + gi
                var hq = DMAOps.submit_linear(
                    thread_id,
                    q.unsafe_offset(h * D).unsafe_bitcast[UInt8](),
                    UInt32(D * DT),
                    Qp_base.unsafe_offset(gi * D).unsafe_bitcast[UInt8](),
                    True,
                    0,
                )
                _ = qshim_udma_wait(hq)

            # K, V prefetch ring: fill up to P_STAGES kv tiles.
            var n_prefetch = num_kv_tiles
            if n_prefetch > P_STAGES:
                n_prefetch = P_STAGES
            for pi in range(n_prefetch):
                var pi_start = pi * BN
                var pi_rows = BN
                if pi_start + pi_rows > kv_len:
                    pi_rows = kv_len - pi_start
                if pi_rows <= 0:
                    continue
                var k_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=K_rm_addr[pi]
                )
                var v_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=V_rm_addr[pi]
                )
                var src_off = pi_start * kv_row_stride_elems
                K_handles[pi] = DMAOps.submit_2d_unsafe(
                    thread_id,
                    k_head_ddr.unsafe_offset(src_off).unsafe_bitcast[UInt8](),
                    k_dst,
                    UInt32(pi_rows),
                    UInt32(D * DT),
                    UInt32(D * DT),
                    UInt32(kv_row_stride_elems * DT),
                    True,
                    0,
                )
                V_handles[pi] = DMAOps.submit_2d_unsafe(
                    thread_id,
                    v_head_ddr.unsafe_offset(src_off).unsafe_bitcast[UInt8](),
                    v_dst,
                    UInt32(pi_rows),
                    UInt32(D * DT),
                    UInt32(D * DT),
                    UInt32(kv_row_stride_elems * DT),
                    True,
                    0,
                )
        sync_threads(thread_id)

        # ---- Init per-head running state. pm_p[gi, t], pl_p[gi, t],
        # pv_p[gi, t, d] : (head_in_group, hvx_thread, d) layout. Each HVX
        # thread initializes its own row across all group heads. ----
        if is_hvx and tidx < NHVX:

            @__llvm_metadata(`llvm.hexagon_hvx`)
            @__allow_legacy_any_origin_fields
            def _hvx_init_state() {mut pm_p, mut pl_p, mut pv_p, imm}:
                for gi in range(group_count):
                    pm_p.unsafe_offset(gi * NHVX + tidx)[] = Float32(-1.0e30)
                    pl_p.unsafe_offset(gi * NHVX + tidx)[] = Float32(0)
                    for vi in range(D_VEC):
                        pv_p.unsafe_store[width=64](
                            (gi * NHVX + tidx) * D + vi * 64,
                            SIMD[.float32, 64](0),
                        )

            _hvx_init_state()
        sync_threads(thread_id)

        # ---- Tile loop. Each tile: wait K/V, score+update for every head
        # in the group, submit next-tile DMA. K/V is loaded ONCE per
        # (kv_h, kvi) and reused across all group heads. ----
        for kvi in range(num_kv_tiles):
            var kv_tile_start = kvi * BN
            var kv_rows = BN
            if kv_tile_start + kv_rows > kv_len:
                kv_rows = kv_len - kv_tile_start
            var stage = kvi % P_STAGES

            comptime if instrumented:
                if core_id == 0 and tidx == 0 and kvi < DEC_MAX_PROFILED_TILES:
                    tile_ts_buf.unsafe_offset(
                        kvi * DEC_TILE_STAMP_SLOTS + 0
                    )[] = read_cycle_counter()

            if is_dma:
                if kv_rows > 0:
                    _ = qshim_udma_wait(K_handles[stage])
                    _ = qshim_udma_wait(V_handles[stage])
            sync_threads(thread_id)

            comptime if instrumented:
                if core_id == 0 and tidx == 0 and kvi < DEC_MAX_PROFILED_TILES:
                    tile_ts_buf.unsafe_offset(
                        kvi * DEC_TILE_STAMP_SLOTS + 1
                    )[] = read_cycle_counter()

            var kp_tile = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=K_rm_addr[stage]
            ).unsafe_bitcast[Scalar[dtype]]()
            var vp_tile = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_rm_addr[stage]
            ).unsafe_bitcast[Scalar[dtype]]()

            # ---- Per-head: score + softmax update for this tile. K/V is
            # already in VTCM; each head reuses it. ----
            for gi in range(group_count):
                var qpg = Qp_base.unsafe_offset(gi * D)

                # Fused score + max-scan loop: 4 HVX threads split j-range.
                # Q is hoisted into registers (D_VEC vectors ≤ 8 for D≤512,
                # well within HVX's 32 vector registers). Max-scan is folded
                # into the score loop, saving one full j-pass.
                var m_new: Float32 = Float32(0)
                var m_old: Float32 = Float32(0)
                if is_hvx and tidx < NHVX:

                    @__llvm_metadata(`llvm.hexagon_hvx`)
                    @__allow_legacy_any_origin_fields
                    def _hvx_score_maxscan() {
                        mut m_old, mut m_new, mut sp, imm
                    }:
                        var per = ceildiv(kv_rows, NHVX)
                        var j0 = tidx * per
                        var j1 = j0 + per
                        if j1 > kv_rows:
                            j1 = kv_rows
                        var q_regs = Array[SIMD[dtype, 64], D_VEC](
                            fill=SIMD[dtype, 64](0)
                        )
                        for vi in range(D_VEC):
                            q_regs[vi] = qpg.unsafe_load[width=64](vi * 64)
                        m_old = pm_p.unsafe_offset(gi * NHVX + tidx)[]
                        m_new = m_old
                        for j in range(j0, j1):
                            var acc = SIMD[.float32, 64](0)
                            for vi in range(D_VEC):
                                var kvec = kp_tile.unsafe_load[width=64](
                                    j * D + vi * 64
                                )
                                acc = fmac_sf_hf[width=64](
                                    acc, q_regs[vi], kvec
                                )
                            var s_j = reduce_add(acc)[0] * sf32
                            sp.unsafe_offset(j)[] = s_j
                            if s_j > m_new:
                                m_new = s_j

                    _hvx_score_maxscan()

                # Online softmax update for this head's running state.
                # Each HVX thread owns its (gi, t) slot.
                if is_hvx and tidx < NHVX:

                    @__llvm_metadata(`llvm.hexagon_hvx`)
                    @__allow_legacy_any_origin_fields
                    def _hvx_softmax_update() {
                        mut m_old, mut m_new, mut sp, imm
                    }:
                        var per = ceildiv(kv_rows, NHVX)
                        var j0 = tidx * per
                        var j1 = j0 + per
                        if j1 > kv_rows:
                            j1 = kv_rows
                        # Lazy rescale: if m_new grew by less than the
                        # threshold, hold the old max and skip the corr exp +
                        # PV rescale. Over-scale cancels in the final O/l.
                        var correction = Float32(1)
                        comptime if lazy_rescale_threshold > 0.0:
                            if m_new - m_old > lazy_rescale_threshold:
                                correction = std_exp(Float32(m_old - m_new))[0]
                            else:
                                m_new = m_old
                        else:
                            if m_new > m_old:
                                correction = std_exp(Float32(m_old - m_new))[0]
                        var l_new = (
                            pl_p.unsafe_offset(gi * NHVX + tidx)[] * correction
                        )
                        # Skip the rescale multiply when correction is 1 (lazy
                        # path or first kvi where the running PV is still zero).
                        var po = Array[SIMD[.float32, 64], D_VEC](
                            fill=SIMD[.float32, 64](0)
                        )
                        if correction == Float32(1):
                            for vi in range(D_VEC):
                                po[vi] = pv_p.unsafe_load[width=64](
                                    (gi * NHVX + tidx) * D + vi * 64
                                )
                        else:
                            var c_vec = SIMD[.float32, 64](correction)
                            for vi in range(D_VEC):
                                po[vi] = (
                                    pv_p.unsafe_load[width=64](
                                        (gi * NHVX + tidx) * D + vi * 64
                                    )
                                    * c_vec
                                )
                        # Vector-batch the fp32 exp at width=32 and overwrite
                        # sp[j] in place with p = exp(s - m_new). At BN=128 and
                        # NHVX=4 the thread range is exactly W=32, collapsing 32
                        # scalar exps to one HVX vector exp. Leftover tail uses
                        # scalar path. fp32 throughout — the cubic-approx exp
                        # was too low precision and destabilized the 12-layer
                        # GPT-2 cascade (output drifted, NaN by L3).
                        comptime W_EXP = 32
                        var j_aligned_end = j0 + ((j1 - j0) // W_EXP) * W_EXP
                        var m_new_v32 = SIMD[.float32, W_EXP](m_new)
                        var jj = j0
                        while jj < j_aligned_end:
                            var s_vec = sp.unsafe_load[width=W_EXP](jj)
                            var p_vec = std_exp(s_vec - m_new_v32)
                            sp.unsafe_store[width=W_EXP](jj, p_vec)
                            for k in range(W_EXP):
                                l_new += p_vec[k]
                            jj += W_EXP
                        while jj < j1:
                            var p = std_exp(
                                Float32(sp.unsafe_offset(jj)[] - m_new)
                            )[0]
                            sp.unsafe_offset(jj)[] = p
                            l_new += p
                            jj += 1
                        # PV accumulate: sp now holds p[j] (fp32); per-j
                        # broadcast and fmac into D_VEC fp32 vectors. Keep
                        # p_j in fp32 for precision (a fp16-cast loses too
                        # many ULPs across many tiles).
                        for j in range(j0, j1):
                            var pv_scalar = SIMD[.float32, 64](
                                sp.unsafe_offset(j)[]
                            )
                            for vi in range(D_VEC):
                                var vvec = vp_tile.unsafe_load[width=64](
                                    j * D + vi * 64
                                ).cast[.float32]()
                                po[vi] += pv_scalar * vvec
                        pm_p.unsafe_offset(gi * NHVX + tidx)[] = m_new
                        pl_p.unsafe_offset(gi * NHVX + tidx)[] = l_new
                        for vi in range(D_VEC):
                            pv_p.unsafe_store[width=64](
                                (gi * NHVX + tidx) * D + vi * 64, po[vi]
                            )

                    _hvx_softmax_update()
                # No barrier between heads: pm/pl/pv slots are (gi, tidx)-
                # owned, so the next gi's score+softmax for the SAME thread
                # cannot race with the previous gi's softmax of the same
                # thread (sequential within thread).

            comptime if instrumented:
                if core_id == 0 and tidx == 0 and kvi < DEC_MAX_PROFILED_TILES:
                    tile_ts_buf.unsafe_offset(
                        kvi * DEC_TILE_STAMP_SLOTS + 2
                    )[] = read_cycle_counter()

            # Sync HVX (still finishing for-gi) with DMA (about to submit
            # next-tile DMA into this slot). Without it, DMA thread races
            # through the for-gi loop (it's all `if is_hvx:` blocks) and
            # starts overwriting the current tile while HVX is still
            # reading it.
            sync_threads(thread_id)

            comptime if instrumented:
                if core_id == 0 and tidx == 0 and kvi < DEC_MAX_PROFILED_TILES:
                    tile_ts_buf.unsafe_offset(
                        kvi * DEC_TILE_STAMP_SLOTS + 3
                    )[] = read_cycle_counter()

            # Submit next-tile DMA into the slot we just consumed.
            if is_dma:
                var next_kvi = kvi + P_STAGES
                if next_kvi < num_kv_tiles:
                    var next_start = next_kvi * BN
                    var next_rows = BN
                    if next_start + next_rows > kv_len:
                        next_rows = kv_len - next_start
                    if next_rows > 0:
                        var k_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                            unsafe_from_address=K_rm_addr[stage]
                        )
                        var v_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                            unsafe_from_address=V_rm_addr[stage]
                        )
                        var src_off = next_start * kv_row_stride_elems
                        K_handles[stage] = DMAOps.submit_2d_unsafe(
                            thread_id,
                            k_head_ddr.unsafe_offset(src_off).unsafe_bitcast[
                                UInt8
                            ](),
                            k_dst,
                            UInt32(next_rows),
                            UInt32(D * DT),
                            UInt32(D * DT),
                            UInt32(kv_row_stride_elems * DT),
                            True,
                            0,
                        )
                        V_handles[stage] = DMAOps.submit_2d_unsafe(
                            thread_id,
                            v_head_ddr.unsafe_offset(src_off).unsafe_bitcast[
                                UInt8
                            ](),
                            v_dst,
                            UInt32(next_rows),
                            UInt32(D * DT),
                            UInt32(D * DT),
                            UInt32(kv_row_stride_elems * DT),
                            True,
                            0,
                        )
            # No barrier here: the sync before submit already held DMA
            # back; HVX and DMA naturally re-converge at the next-iter
            # barrier-281 (DMA waits K_handles[next_stage], HVX waits at
            # the barrier).

        # ---- End kv tile loop. Reduce + write output for each head in
        # the group. Each HVX thread cooperates on the D-axis via
        # round-robin parallelism (vi tidx-strided). ----
        for gi in range(group_count):
            var h = group_first + gi
            var out_head_ddr = output.unsafe_offset(h * D)
            if is_hvx and tidx < NHVX:

                @__llvm_metadata(`llvm.hexagon_hvx`)
                @__allow_legacy_any_origin_fields
                def _hvx_reduce_out() {mut out_head_ddr, imm}:
                    # Global max M across 4 thread partials for this head.
                    var M = pm_p.unsafe_offset(gi * NHVX + 0)[]
                    for t in range(1, NHVX):
                        var v_ = pm_p.unsafe_offset(gi * NHVX + t)[]
                        if v_ > M:
                            M = v_
                    var w_arr = Array[Float32, NHVX](fill=Float32(0))
                    for t in range(NHVX):
                        w_arr[t] = std_exp(
                            Float32(pm_p.unsafe_offset(gi * NHVX + t)[] - M)
                        )[0]
                    var L = Float32(0)
                    for t in range(NHVX):
                        L += pl_p.unsafe_offset(gi * NHVX + t)[] * w_arr[t]
                    var inv_L = Float32(1) / L if L > 0 else Float32(0)
                    var inv_L_vec = SIMD[.float32, 64](inv_L)
                    for vi in range(tidx, D_VEC, NHVX):
                        var acc = SIMD[.float32, 64](0)
                        for t in range(NHVX):
                            acc += pv_p.unsafe_load[width=64](
                                (gi * NHVX + t) * D + vi * 64
                            ) * SIMD[.float32, 64](w_arr[t])
                        acc = acc * inv_L_vec
                        out_head_ddr.unsafe_store[width=64](
                            vi * 64, acc.cast[dtype]()
                        )

                _hvx_reduce_out()
            # No barrier between heads: each iteration writes a disjoint
            # out_head_ddr range; threads within a head also write disjoint
            # vi-strided ranges.
