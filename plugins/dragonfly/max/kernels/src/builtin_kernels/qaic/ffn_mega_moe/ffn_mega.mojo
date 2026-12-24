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
"""Dragonfly fused MoE FFN kernel, HMX arm.

Per work unit `(expert, row tile)`:

```text
P0  stage A once: DMA + croutonize into K1 consecutive MC x KC1 croutons
P1  for n1 in N1:                 one pass per gate|up column tile
      for k in K1:                one HMX call per k-tile; K1 == 1 when the
                                  contraction fits one call, and then no
                                  partials and no fold exist
      activation -> Act[:, n1 slice]
P2  for n2 in NT:                 down projection, single-K over the whole
                                  Act, output ring + deferred row-major store
```

`Act` is what makes the down projection independent of the gate|up tiling:
each n1 pass writes a column slice of it, so stage 3 contracts over its full
width in one call however narrow `NC1` is.

`NUM_SPLIT > 1` splits each expert into that many column slices of
`moe_dim`, a unit being `(expert, row tile, slice)` with every width above
the slice's: gate, up and the activation are column-local, and the down
projection over a slice's columns is a partial of the full output row,
stored to that slice's plane of the partials and summed by the fused
combine. It fills cores the routed rows leave idle; `NUM_SPLIT == 1` is the
unsplit kernel, none of the split code compiled in.
"""

from std.math import ceildiv
from max.gpu.host import DeviceContext, Dim
from qaic_max.hmx import (
    HMXMatmulDims,
    hmx_crouton_matmul_16b,
    hmx_matmul_bias_init_16b,
)
from qaic_max.qshim import (
    qshim_sync_nsps,
    qshim_udma_wait,
)
from qaic_max.sync import sync_threads
from qaic_max.dma import DMAPointer
from qaic_max.target import (
    hmx_thread_id,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
    NPU_ALL_THREADS,
    nsp_mask,
)

from .ffn_io import (
    FFN_A_LOAD_PERMUTED,
    FFN_DMA_TID,
    _clamp,
    _ffn_load_expert_table,
    _ffn_load_row_window,
    _ffn_issue_a,
    _ffn_issue_a_gathered,
    _ffn_issue_bd,
    _ffn_issue_bd_slice,
    _ffn_issue_bgu,
    _ffn_issue_bgu_slice,
    _ffn_tail,
    _ffn_issue_tail_stores,
)
from .ffn_vector import (
    FFN_FOLD_LANES,
    FFN_STRIP_MASK,
    FFN_NUM_LANES,
    _ffn_crouton_a_hvx,
    _ffn_fold_range,
    _ffn_zero_fill_a,
    _ffn_activation_gu_crouton,
    _ffn_convert_b,
    _ffn_zero_fill_b,
    _ffn_zero_fill_bd_pad,
    _ffn_zero_fill_gu_gap,
    _ffn_zero_fill_mxfp6_ktail,
)

from ..matmul.matmul_universal_impl import (
    _decompress_mxfp6_b_tile_generic,
)
from ..mxfp6 import (
    MXFP6_BLOCK_SIZE,
    MXFP6_NUM_ELEMENTS_PER_CHUNK,
)

from ..utils import DRAGONFLY_NUM_CORES
from .ffn_activation import ffn_act_type, ffn_gelu_tanh
from .ffn_combine import (
    _ffn_combine_phase_b,
    ffn_combine_plan,
    ffn_combine_plan_dims,
    ffn_combine_working_set,
)
from .ffn_scheduler import ARM_HMX, FFNScheduler
from .ffn_tile_config import ffn_find_tile
from .ffn_trace import (
    FFNTrace,
    FFN_STAMP,
    FFN_EV_A_POST,
    FFN_EV_A_PRE,
    FFN_EV_ACT,
    FFN_EV_CPOST,
    FFN_EV_DN_END,
    FFN_EV_DN_POST,
    FFN_EV_DN_PRE,
    FFN_EV_DN_START,
    FFN_EV_DN_STRIP,
    FFN_EV_DRAIN,
    FFN_EV_ENTRY,
    FFN_EV_GU_FOLD,
    FFN_EV_GU_MM,
    FFN_EV_GU_POST,
    FFN_EV_GU_PRE,
    FFN_EV_M_A,
    FFN_EV_M_K,
    FFN_EV_M_N1,
    FFN_EV_M_NT,
    FFN_EV_M_UNIT,
    FFN_EV_NSP,
    FFN_EV_SCHED,
    FFN_EV_W_A,
    FFN_EV_W_BD,
    FFN_EV_W_C_DN,
    FFN_EV_W_C_DRAIN,
    FFN_EV_W_C_END,
    FFN_EV_W_G,
    FFN_EV_W_PREV,
    FFN_EV_W_U,
)
from .ffn_vtcm import (
    FFNArena,
    FFN_MAX_A_STAGES,
    FFN_PROLOGUE_ROWS,
    FFN_MAX_BD_SLOTS,
    FFN_MAX_EXPERT_SLOTS,
    FFN_VTCM_BUDGET,
    FFNTileShape,
    FFNVtcm,
    ffn_chunk_bytes,
)

# Every masked barrier is a counting barrier over exactly the mask's members:
# a thread outside the mask that reaches one fires `participates` under
# assertions and corrupts the count without them (a hang). So the region
# around each masked barrier is entered only by the mask's members, by
# control flow.

# Row strips per HMX call; a tile shorter than 32 * FFN_HMX_STRIPS rows takes
# as many 32-row strips as it holds (the `HMX_STRIPS` parameter defaults).
comptime FFN_HMX_STRIPS: Int = 4
comptime FFN_NUM_CORES: Int = DRAGONFLY_NUM_CORES

comptime FFN_NC2: Int = 704

# Width unit of a `moe_dim` slice: an HMX tile, or under MXFP6 the down
# weight's quantization chunk, which a slice's contraction cannot cut.
comptime FFN_SLICE_GRANULE: Int = 32
comptime FFN_SLICE_GRANULE_MXFP6: Int = (
    MXFP6_NUM_ELEMENTS_PER_CHUNK // MXFP6_BLOCK_SIZE
)


@inline(.always)
def _round_up(x: Int, m: Int) -> Int:
    return (x + m - 1) // m * m


@inline(.always)
def _ffn_slice_cols[
    NUM_SPLIT: Int, B_MXFP6: Bool
](slice: Int, moe_dim: Int) -> Tuple[Int, Int]:
    """`(col_start, cols)` of `moe_dim` slice `slice`: granules `[slice * G //
    NUM_SPLIT, (slice + 1) * G // NUM_SPLIT)` of the `G` that cover
    `moe_dim`, the last clipped. Unsplit, the whole `moe_dim`."""
    comptime if NUM_SPLIT == 1:
        return (0, moe_dim)
    comptime GRANULE = (
        FFN_SLICE_GRANULE_MXFP6 if B_MXFP6 else FFN_SLICE_GRANULE
    )
    var num_granules = ceildiv(moe_dim, GRANULE)
    var lo = slice * num_granules // NUM_SPLIT * GRANULE
    var hi = min((slice + 1) * num_granules // NUM_SPLIT * GRANULE, moe_dim)
    return (lo, hi - lo)


def _log2_floor(x: Int) -> Int:
    var n = 0
    while (2 << n) <= x:
        n += 1
    return n


@inline(.always)
def _ffn_hmx_call(
    lhs_cr: ImmPointer[UInt8, _],
    rhs_cr: ImmPointer[UInt8, _],
    dst_cr: MutPointer[UInt8, _],
    r0: Int,
    r1: Int,
    kc: Int,
    nc: Int,
):
    """One HMX call over rows `[r0, r1)`: `lhs_cr[r0:r1] x rhs_cr ->
    dst_cr[r0:r1]`, every operand a crouton with row-block stride `kc`
    (LHS) or `nc` (output). Scalar issue only; HMX thread only."""
    var dims = HMXMatmulDims(r1 - r0, nc, kc)
    _ = hmx_crouton_matmul_16b(
        dst_cr.unsafe_offset(r0 * nc * 2),
        lhs_cr.unsafe_offset(r0 * kc * 2),
        rhs_cr,
        Pointer(to=dims),
        clear_acc=True,
        write_dst=True,
    )


@inline(.always)
def _ffn_hmx_strips(
    lhs_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    rhs_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    MC: Int,
    HMX_STRIPS: Int,
    mc_curr: Int,
    kc: Int,
    nc: Int,
):
    """`mc_curr` rows as `HMX_STRIPS` row strips of `MC // HMX_STRIPS`."""
    var ROWS_PER_STRIP = MC // HMX_STRIPS
    for s in range(HMX_STRIPS):
        var r0 = s * ROWS_PER_STRIP
        var r1 = min(r0 + ROWS_PER_STRIP, mc_curr)
        if r1 <= r0:
            break
        _ffn_hmx_call(lhs_cr, rhs_cr, dst_cr, r0, r1, kc, nc)


@inline(.always)
def _ffn_convert_b_dispatch[
    NUM_LANES: Int,
    B_MXFP6: Bool = False,
    B_MXFP4: Bool = False,
    B_MXFP8: Bool = False,
](
    B_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    B_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    n_rows: Int,
    k_cols: Int,
    lane: UInt32,
):
    """Crouton conversion or dequantization of B matrix. `B_MXFP6` is set for
    every MX fixed grid; `B_MXFP4` / `B_MXFP8` select the width's decoder."""
    comptime if B_MXFP6:
        _decompress_mxfp6_b_tile_generic[B_MXFP4, B_MXFP8](
            lane, B_raw, B_cr, k_cols, n_rows
        )
    else:
        _ffn_convert_b[NUM_LANES](B_cr, B_raw, n_rows, k_cols, lane)


@inline(.never)
def ffn_mega_kernel[
    dtype: DType,
    loss_scale_recip: Int,
    FUSE_COMBINE: Bool = False,
    TOP_K: Int = 1,
    B_MXFP6: Bool = False,
    A_LOAD: Int = FFN_A_LOAD_PERMUTED,
    NUM_SPLIT: Int = 1,
    act: ffn_act_type = ffn_gelu_tanh,
    B_MXFP4: Bool = False,
    B_MXFP8: Bool = False,
    INTERLEAVED: Bool = False,
    GATE_UP_BIAS: Bool = False,
](
    A_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_gu_dev: DMAPointer[UInt8, _],
    W_dn_dev: DMAPointer[UInt8, _],
    C_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    moe_dim: Int,
    MC: Int,
    KC1: Int,
    NC2: Int,
    NCg: Int,
    NCgu: Int,
    NC1: Int,
    ARB: Int,
    A_STAGES: Int,
    BD_SLOTS: Int,
    HMX_STRIPS: Int,
    gu_stride_bytes: Int,
    dn_stride_bytes: Int,
    num_cores: Int,
    partials: Pointer[UInt8, MutUnsafeAnyOrigin],
    router_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    num_tokens: Int,
    pb_per_core: Int,
    pb_tb: Int,
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    partials_rows: Int,
    pb_n_chan: Int,
    remap_roles: Bool = False,
    gu_bias_dev: Optional[Pointer[Scalar[dtype], MutUnsafeAnyOrigin]] = None,
):
    """Persistent device entry point (see the module docstring). `remap_roles`:
    HVX workers on threads 0-3, HMX/DMA on 4. `@inline(.never)` is load-bearing:
    fusing the chain hangs the JIT.

    `INTERLEAVED` reads `W_gu_dev` with each expert's gate and up rows in
    pairs. `GATE_UP_BIAS` adds `gu_bias_dev`, `[E_w, 2 * moe_dim]` in the
    same row order, to gate and up before `act`."""
    comptime assert dtype == .float16, "ffn_mega_kernel: fp16 only"
    comptime assert B_MXFP6 or not (
        B_MXFP4 or B_MXFP8
    ), "ffn_mega_kernel: B_MXFP4 / B_MXFP8 refine B_MXFP6 (any MX grid)"
    comptime assert not (
        B_MXFP4 and B_MXFP8
    ), "ffn_mega_kernel: B_MXFP4 and B_MXFP8 are exclusive"
    comptime assert (
        A_LOAD == FFN_A_LOAD_PERMUTED or FUSE_COMBINE
    ), "ffn_mega_kernel: a gathered A load needs the fused combine's operands"
    comptime assert (
        NUM_SPLIT == 1 or FUSE_COMBINE
    ), "ffn_mega_kernel: a moe_dim split needs the fused combine's partials"
    comptime assert not (INTERLEAVED or GATE_UP_BIAS) or (
        NUM_SPLIT == 1 and not FUSE_COMBINE and not B_MXFP6
    ), "ffn_mega_kernel: interleaved rows and a bias are fp16, unsplit only"
    comptime GATHER: Bool = A_LOAD != FFN_A_LOAD_PERMUTED
    comptime NUM_LANES: Int = FFN_NUM_LANES
    comptime VEC_4LANE: Bool = NUM_LANES == 4

    var shape = FFNTileShape(
        mc=MC,
        kc1=KC1,
        nc1=NC1,
        nc2=NC2,
        ncg=NCg,
        ncgu=NCgu,
        arb=ARB,
        a_stages=A_STAGES,
        bd_slots=BD_SLOTS,
        hmx_strips=HMX_STRIPS,
        mxfp6=B_MXFP6,
        mxfp4=B_MXFP4,
        mxfp8=B_MXFP8,
    )
    var vt = FFNVtcm(shape, hidden)

    var core = Int(npu_core_idx())
    var effective_num_cores = min(num_cores, npu_num_cores())
    var thread_id = UInt32(npu_thread_idx())
    var tr = FFNTrace(core, thread_id)
    comptime if FFN_STAMP:
        tr.open(
            partials,
            (NUM_SPLIT * num_tokens * TOP_K * hidden * 2 + 63) // 64 * 64,
            core,
            thread_id,
        )
    var remap = remap_roles and VEC_4LANE
    var is_hmx = thread_id == UInt32(hmx_thread_id())
    var dma_tid = hmx_thread_id() if remap else FFN_DMA_TID
    var is_dma = thread_id == UInt32(dma_tid)
    var is_lane = (thread_id < UInt32(NUM_LANES)) if remap else (
        (thread_id >= 1) if VEC_4LANE else (thread_id < UInt32(NUM_LANES))
    )
    var lane = thread_id if remap else (
        UInt32(Int(thread_id) - 1) if VEC_4LANE else thread_id
    )

    if is_hmx:
        _ = hmx_matmul_bias_init_16b()
    if is_dma:
        _ffn_load_expert_table(
            thread_id,
            expert_start_indices,
            expert_ids,
            num_total_experts,
            vt.tab_starts(),
            vt.tab_ids(),
        )
    comptime if FFN_STAMP:
        tr.sync(thread_id, FFN_EV_ENTRY)
    else:
        sync_threads(thread_id)

    var sched = FFNScheduler[ARM_HMX, NUM_SPLIT=NUM_SPLIT](
        vt.tab_starts(), vt.tab_ids(), num_total_experts, MC
    )
    var t_sched = tr.begin()
    var work = sched.fetch_next_valid(core, effective_num_cores)
    comptime if FFN_STAMP:
        tr.end(FFN_EV_SCHED, t_sched)

    var K1 = shape.k_tiles(hidden)
    var N1 = shape.n1_passes()
    var NT = shape.n2_tiles(hidden)
    var GU = shape.gu()
    var leg = shape.leg()
    var needs_k_fold = shape.needs_k_fold(hidden)
    var N_pad3 = _round_up(hidden, 32)
    var h_a = Array[UInt32, FFN_MAX_A_STAGES](fill=UInt32(0))
    var h_g = Array[UInt32, 2](fill=UInt32(0))
    var h_u = Array[UInt32, 2](fill=UInt32(0))
    var h_bd = Array[UInt32, FFN_MAX_BD_SLOTS](fill=UInt32(0))
    # Widest `nc_curr` each stage-3 slot has had its K-pad cleared for. A
    # later, wider tile landing on the same slot must clear its own.
    var bd_zeroed = Array[Int32, FFN_MAX_BD_SLOTS](fill=Int32(0))
    var h_c: UInt32 = 0
    var pending = False
    comptime SPLIT: Bool = NUM_SPLIT > 1

    while not work.is_done():
        var Wgu = W_gu_dev.unsafe_offset(work.expert_id * gu_stride_bytes)
        var Wd = W_dn_dev.unsafe_offset(work.expert_id * dn_stride_bytes)
        var gu_bias = gu_bias_dev
        comptime if GATE_UP_BIAS:
            if case .some(b) = gu_bias_dev:
                gu_bias = b.unsafe_offset(work.expert_id * 2 * moe_dim)
        var row_base = work.a_row_start
        var mc_real = work.m_count
        comptime if FFN_STAMP:
            tr.mark(FFN_EV_M_UNIT, mc_real)
        comptime if FFN_STAMP:
            tr.count_unit(mc_real)
        var mc_curr = work.mc_curr
        var n_blk = ceildiv(mc_curr, ARB)
        var n_pro = K1 * n_blk
        var nbd = min(BD_SLOTS, NT)
        # The unit's slice: columns `[col0, col0 + cols)` of each leg, `kpad`
        # its stage-3 contraction and `Act`'s width, `nc1` its gate|up tile.
        # Every one is immutable and, unsplit, folds to the launch-wide
        # value: a split-only reassignment would change the unsplit code.
        var slice = sched.last_slice()
        var (col0, cols) = _ffn_slice_cols[NUM_SPLIT, B_MXFP6](slice, moe_dim)
        var kpad = _round_up(cols, 64) if SPLIT else NCg
        var nc1 = min(NC1, _round_up(cols, 32)) if SPLIT else NC1
        var gu = 2 * nc1 if SPLIT else GU
        var n1_passes = ceildiv(_round_up(cols, 32), nc1) if SPLIT else N1
        var out_base = (
            partials.unsafe_offset(
                slice * num_tokens * TOP_K * hidden * 2
            ) if SPLIT else partials
        ) if FUSE_COMBINE else C_dev
        comptime if SPLIT:
            # Slices differ in width, and so in the stage-3 K-pad left in
            # the slots.
            for i in range(FFN_MAX_BD_SLOTS):
                bd_zeroed[i] = Int32(0)

        # Stage 3 stages its tail over the prologue's run, so the previous
        # unit's last store must retire before A is restaged.
        if is_dma:
            if pending:
                comptime if FFN_STAMP:
                    tr.wait(h_c, FFN_EV_W_PREV)
                else:
                    _ = qshim_udma_wait(h_c)
                pending = False
            comptime if GATHER:
                # `Act` is dead until the first n1 pass writes it, and its
                # MC * NCg * 2 bytes always hold the MC * 4-byte window.
                _ffn_load_row_window(
                    thread_id, token_expert_order, row_base, mc_real, vt.act()
                )
            for q in range(min(A_STAGES, n_pro)):
                comptime if GATHER:
                    h_a[q] = _ffn_issue_a_gathered[A_LOAD, TOP_K](
                        thread_id,
                        A_dev,
                        vt.act(),
                        vt.a_rm(q),
                        q // n_blk,
                        q % n_blk,
                        ARB,
                        mc_real,
                        KC1,
                        hidden,
                    )
                else:
                    h_a[q] = _ffn_issue_a(
                        thread_id,
                        A_dev,
                        vt.a_rm(q),
                        row_base,
                        q // n_blk,
                        q % n_blk,
                        ARB,
                        mc_real,
                        KC1,
                        hidden,
                    )

        # ---- P0: A leaves DDR once and is croutonized once, into the
        # k-tile-indexed bulk every n1 pass then re-reads from VTCM ----
        comptime if FFN_STAMP:
            tr.mark(FFN_EV_M_A, n_pro)
        for q in range(n_pro):
            var slot = q % A_STAGES
            var kk = q // n_blk
            var blk = q % n_blk
            if is_dma and h_a[slot] != 0:
                comptime if FFN_STAMP:
                    tr.wait(h_a[slot], FFN_EV_W_A)
                else:
                    _ = qshim_udma_wait(h_a[slot])
            comptime if FFN_STAMP:
                tr.sync(thread_id, FFN_EV_A_PRE)
            else:
                sync_threads(thread_id)
            if is_lane:
                var rows = _clamp(mc_curr - blk * ARB, 0, ARB)
                var kc_valid = _clamp(hidden - kk * KC1, 0, KC1)
                if kc_valid < KC1:
                    _ffn_zero_fill_a[dtype, NUM_LANES](
                        vt.a_rm(slot), rows, KC1, kc_valid, lane
                    )
                _ffn_crouton_a_hvx[dtype, NUM_LANES](
                    vt.a_rm(slot),
                    vt.a_cr(kk).unsafe_offset(blk * ARB * KC1 * 2),
                    rows,
                    KC1,
                    lane,
                )
            comptime if FFN_STAMP:
                tr.sync(thread_id, FFN_EV_A_POST)
            else:
                sync_threads(thread_id)
            if is_dma and q + A_STAGES < n_pro:
                var nq = q + A_STAGES
                comptime if GATHER:
                    h_a[slot] = _ffn_issue_a_gathered[A_LOAD, TOP_K](
                        thread_id,
                        A_dev,
                        vt.act(),
                        vt.a_rm(slot),
                        nq // n_blk,
                        nq % n_blk,
                        ARB,
                        mc_real,
                        KC1,
                        hidden,
                    )
                else:
                    h_a[slot] = _ffn_issue_a(
                        thread_id,
                        A_dev,
                        vt.a_rm(slot),
                        row_base,
                        nq // n_blk,
                        nq % n_blk,
                        ARB,
                        mc_real,
                        KC1,
                        hidden,
                    )

        # ---- P1: one pass per gate|up column tile ----
        if is_dma:
            comptime if SPLIT:
                _ffn_issue_bgu_slice[B_MXFP6, B_MXFP4, B_MXFP8](
                    thread_id,
                    Wgu,
                    vt.bgu_raw(0),
                    0,
                    0,
                    nc1,
                    KC1,
                    hidden,
                    moe_dim,
                    leg,
                    col0,
                    cols,
                    h_g[0],
                    h_u[0],
                )
            else:
                _ffn_issue_bgu[B_MXFP6, B_MXFP4, B_MXFP8, INTERLEAVED](
                    thread_id,
                    Wgu,
                    vt.bgu_raw(0),
                    0,
                    0,
                    NC1,
                    KC1,
                    hidden,
                    moe_dim,
                    leg,
                    h_g[0],
                    h_u[0],
                )
        comptime if FFN_STAMP:
            tr.mark(FFN_EV_M_N1, n1_passes)
        for n1 in range(n1_passes):
            # Rows the weight DMA really fills. `real_w` rounds that to the
            # crouton tile; the activation zeroes `[real_w, out_w)` itself, so
            # a pad-only pass needs no raw fill of its own.
            var real_rows = _clamp(cols - n1 * nc1, 0, nc1)
            # A pad-only pass has nothing to convert or multiply: the
            # activation below zeroes its columns. Uniform across threads.
            var k_trips = K1 if real_rows > 0 else 0
            comptime if FFN_STAMP:
                tr.mark(FFN_EV_M_K, k_trips)
            var real_w = _round_up(real_rows, 32)
            # Split, the last pass also writes the pad `[round32(cols),
            # kpad)`, so a slice never takes a pad-only pass.
            var out_w = (
                kpad - n1 * nc1 if n1 == n1_passes - 1 else nc1
            ) if SPLIT else _clamp(kpad - n1 * nc1, 0, nc1)
            for k in range(k_trips):
                var step = n1 * K1 + k
                var bs = step % 2
                var kc_valid = _clamp(hidden - k * KC1, 0, KC1)
                if is_dma:
                    # A pad-only pass issues no DMA, so it leaves no handle.
                    if h_g[bs] != 0:
                        comptime if FFN_STAMP:
                            tr.wait(h_g[bs], FFN_EV_W_G)
                        else:
                            _ = qshim_udma_wait(h_g[bs])
                    if h_u[bs] != 0:
                        comptime if FFN_STAMP:
                            tr.wait(h_u[bs], FFN_EV_W_U)
                        else:
                            _ = qshim_udma_wait(h_u[bs])
                elif is_lane:
                    comptime if not B_MXFP6:
                        if real_rows < nc1:
                            _ffn_zero_fill_gu_gap[dtype, NUM_LANES](
                                vt.bgu_raw(bs), KC1, real_rows, nc1, lane
                            )
                        if kc_valid < KC1:
                            _ffn_zero_fill_b[dtype, NUM_LANES](
                                vt.bgu_raw(bs), gu, KC1, kc_valid, lane
                            )
                    else:
                        if kc_valid < KC1:
                            _ffn_zero_fill_mxfp6_ktail[
                                NUM_LANES, B_MXFP4, B_MXFP8
                            ](vt.bgu_raw(bs), gu, KC1, kc_valid, lane)
                comptime if FFN_STAMP:
                    tr.sync(thread_id, FFN_EV_GU_PRE)
                else:
                    sync_threads(thread_id)
                if is_lane:
                    _ffn_convert_b_dispatch[
                        NUM_LANES, B_MXFP6, B_MXFP4, B_MXFP8
                    ](vt.bgu_cr(bs), vt.bgu_raw(bs), gu, KC1, lane)
                comptime if FFN_STAMP:
                    tr.sync(thread_id, FFN_EV_GU_POST)
                else:
                    sync_threads(thread_id)
                if is_dma and step + 1 < n1_passes * K1:
                    comptime if SPLIT:
                        _ffn_issue_bgu_slice[B_MXFP6, B_MXFP4, B_MXFP8](
                            thread_id,
                            Wgu,
                            vt.bgu_raw(1 - bs),
                            (step + 1) // K1,
                            (step + 1) % K1,
                            nc1,
                            KC1,
                            hidden,
                            moe_dim,
                            leg,
                            col0,
                            cols,
                            h_g[1 - bs],
                            h_u[1 - bs],
                        )
                    else:
                        _ffn_issue_bgu[B_MXFP6, B_MXFP4, B_MXFP8, INTERLEAVED](
                            thread_id,
                            Wgu,
                            vt.bgu_raw(1 - bs),
                            (step + 1) // K1,
                            (step + 1) % K1,
                            NC1,
                            KC1,
                            hidden,
                            moe_dim,
                            leg,
                            h_g[1 - bs],
                            h_u[1 - bs],
                        )
                if is_hmx:
                    comptime if SPLIT:
                        _ffn_hmx_strips(
                            vt.a_cr(k),
                            vt.bgu_cr(bs),
                            vt.cc_gu() if k == 0 else vt.cc_cr(),
                            MC,
                            HMX_STRIPS,
                            mc_curr,
                            KC1,
                            gu,
                        )
                    else:
                        _ffn_hmx_strips(
                            vt.a_cr(k),
                            vt.bgu_cr(bs),
                            vt.cc_gu() if k == 0 else vt.cc_cr(),
                            MC,
                            HMX_STRIPS,
                            mc_curr,
                            KC1,
                            GU,
                        )
                comptime if FFN_STAMP:
                    tr.sync(thread_id, FFN_EV_GU_MM)
                else:
                    sync_threads(thread_id)
                if needs_k_fold and k >= 1:
                    if is_lane:
                        _ffn_fold_range[NUM_LANES](
                            vt.cc_gu(), vt.cc_cr(), mc_curr * gu, lane
                        )
                    comptime if FFN_STAMP:
                        tr.sync(thread_id, FFN_EV_GU_FOLD)
                    else:
                        sync_threads(thread_id)
            if is_lane:
                _ffn_activation_gu_crouton[
                    dtype,
                    NUM_LANES,
                    loss_scale_recip,
                    act,
                    GATE_UP_BIAS,
                    INTERLEAVED,
                ](
                    vt.cc_gu(),
                    vt.act().unsafe_offset(n1 * nc1 * 32 * 2),
                    mc_curr,
                    gu,
                    min(real_w, out_w),
                    out_w,
                    kpad,
                    lane,
                    gu_bias,
                    col0 + n1 * nc1,
                    moe_dim,
                )
            comptime if FFN_STAMP:
                tr.sync(thread_id, FFN_EV_ACT)
            else:
                sync_threads(thread_id)

        # ---- P2: down projection, single-K over the whole activation ----
        if is_dma:
            for i in range(nbd):
                comptime if SPLIT:
                    h_bd[i] = _ffn_issue_bd_slice[B_MXFP6, B_MXFP4, B_MXFP8](
                        thread_id,
                        Wd,
                        vt.bd_raw(i),
                        i,
                        hidden,
                        moe_dim,
                        NC2,
                        col0,
                        cols,
                        kpad,
                    )
                else:
                    h_bd[i] = _ffn_issue_bd[B_MXFP6, B_MXFP4, B_MXFP8](
                        thread_id,
                        Wd,
                        vt.bd_raw(i),
                        i,
                        hidden,
                        moe_dim,
                        NC2,
                        NCg,
                    )
        comptime if FFN_STAMP:
            tr.sync(thread_id, FFN_EV_DN_START)
        else:
            sync_threads(thread_id)

        var nc_curr_prev = 0
        var nc_real_prev = 0
        comptime if FFN_STAMP:
            tr.mark(FFN_EV_M_NT, NT)
        for i in range(NT):
            var cslot = i % 2
            var bslot = i % BD_SLOTS
            var col_start = i * NC2
            var nc_curr = min(NC2, N_pad3 - col_start)
            var nc_real = _clamp(hidden - col_start, 0, nc_curr)
            if is_dma:
                comptime if FFN_STAMP:
                    tr.wait(h_bd[bslot], FFN_EV_W_BD)
                else:
                    _ = qshim_udma_wait(h_bd[bslot])
                if pending:
                    comptime if FFN_STAMP:
                        tr.wait(h_c, FFN_EV_W_C_DN)
                    else:
                        _ = qshim_udma_wait(h_c)
                    pending = False
            if is_lane and cols < kpad and nc_curr > Int(bd_zeroed[bslot]):
                comptime if not B_MXFP6:
                    _ffn_zero_fill_bd_pad[dtype, NUM_LANES](
                        vt.bd_raw(bslot), nc_curr, kpad, cols, lane
                    )
                bd_zeroed[bslot] = Int32(nc_curr)
            comptime if FFN_STAMP:
                tr.sync(thread_id, FFN_EV_DN_PRE)
            else:
                sync_threads(thread_id)
            if is_lane:
                _ffn_convert_b_dispatch[NUM_LANES, B_MXFP6, B_MXFP4, B_MXFP8](
                    vt.bd_cr(bslot), vt.bd_raw(bslot), NC2, kpad, lane
                )
            comptime if FFN_STAMP:
                tr.sync(thread_id, FFN_EV_DN_POST)
            else:
                sync_threads(thread_id)
            if is_dma and i + BD_SLOTS < NT:
                comptime if SPLIT:
                    h_bd[bslot] = _ffn_issue_bd_slice[
                        B_MXFP6, B_MXFP4, B_MXFP8
                    ](
                        thread_id,
                        Wd,
                        vt.bd_raw(bslot),
                        i + BD_SLOTS,
                        hidden,
                        moe_dim,
                        NC2,
                        col0,
                        cols,
                        kpad,
                    )
                else:
                    h_bd[bslot] = _ffn_issue_bd[B_MXFP6, B_MXFP4, B_MXFP8](
                        thread_id,
                        Wd,
                        vt.bd_raw(bslot),
                        i + BD_SLOTS,
                        hidden,
                        moe_dim,
                        NC2,
                        NCg,
                    )
            # The convert team unpacks the previous tile under the HMX call;
            # the HMX thread is outside that tail's barrier mask.
            if is_hmx:
                _ffn_hmx_strips(
                    vt.act(),
                    vt.bd_cr(bslot),
                    vt.cout(cslot),
                    MC,
                    HMX_STRIPS,
                    mc_curr,
                    kpad,
                    nc_curr,
                )
            elif i >= 1:
                if remap:
                    _ffn_tail[dtype, False, NUM_LANES](
                        out_base,
                        vt.cout(1 - cslot),
                        vt.rm(),
                        row_base,
                        col_start - NC2,
                        mc_curr,
                        mc_real,
                        nc_curr_prev,
                        nc_real_prev,
                        hidden,
                        thread_id,
                        is_hmx,
                        is_lane,
                        lane,
                        h_c,
                        pending,
                        dma_tid,
                    )
                else:
                    _ffn_tail[dtype, False, FFN_FOLD_LANES](
                        out_base,
                        vt.cout(1 - cslot),
                        vt.rm(),
                        row_base,
                        col_start - NC2,
                        mc_curr,
                        mc_real,
                        nc_curr_prev,
                        nc_real_prev,
                        hidden,
                        thread_id,
                        is_hmx,
                        is_lane,
                        lane,
                        h_c,
                        pending,
                    )
            if remap:
                # The HMX thread is the DMA thread: it rejoins the core here,
                # after its call, and submits the stores of the tile the
                # lanes unpacked into `rm`.
                sync_threads(thread_id)
                if is_dma and i >= 1:
                    _ffn_issue_tail_stores(
                        thread_id,
                        vt.rm(),
                        out_base,
                        row_base,
                        col_start - NC2,
                        mc_real,
                        nc_curr_prev,
                        nc_real_prev,
                        hidden,
                        h_c,
                        pending,
                    )
            elif not is_dma:
                comptime if FFN_STAMP:
                    tr.sync_mask[Int(FFN_STRIP_MASK)](
                        thread_id, FFN_EV_DN_STRIP
                    )
                else:
                    sync_threads[Int(FFN_STRIP_MASK)](thread_id)
            nc_curr_prev = nc_curr
            nc_real_prev = nc_real
        if is_dma and pending:
            comptime if FFN_STAMP:
                tr.wait(h_c, FFN_EV_W_C_END)
            else:
                _ = qshim_udma_wait(h_c)
            pending = False
        comptime if FFN_STAMP:
            tr.sync(thread_id, FFN_EV_DN_END)
        else:
            sync_threads(thread_id)
        _ffn_tail[dtype, True, NUM_LANES](
            out_base,
            vt.cout((NT - 1) % 2),
            vt.rm(),
            row_base,
            (NT - 1) * NC2,
            mc_curr,
            mc_real,
            nc_curr_prev,
            nc_real_prev,
            hidden,
            thread_id,
            is_hmx,
            is_lane,
            lane,
            h_c,
            pending,
            dma_tid,
        )

        t_sched = tr.begin()
        work = sched.fetch_next_valid(core, effective_num_cores)
        comptime if FFN_STAMP:
            tr.end(FFN_EV_SCHED, t_sched)

    if is_dma and pending:
        comptime if FFN_STAMP:
            tr.wait(h_c, FFN_EV_W_C_DRAIN)
        else:
            _ = qshim_udma_wait(h_c)
    comptime if FFN_STAMP:
        tr.sync(thread_id, FFN_EV_DRAIN)
    else:
        sync_threads(thread_id)

    comptime if FUSE_COMBINE:
        # The DMA thread has waited its last tail
        # store, so this core's partials are in DDR; the cross-core barrier
        # makes every core's so before any core reads them. Every launched
        # core must arrive, work or no work, so the mask is the whole grid.
        if is_dma:
            comptime if FFN_STAMP:
                tr.sync_nsps(UInt32(nsp_mask(effective_num_cores)), FFN_EV_NSP)
            else:
                _ = qshim_sync_nsps(UInt32(nsp_mask(effective_num_cores)))
        comptime if FFN_STAMP:
            tr.sync(thread_id, FFN_EV_CPOST)
        else:
            sync_threads(thread_id)

        # Phase B overlays the dead phase-A arena. The HMX thread issues
        # nothing here, so every lane computes; no masked barrier.
        debug_assert[assert_mode="safe"](
            vt.off_phase_b()
            + ffn_combine_working_set[TOP_K](pb_tb, hidden, NUM_SPLIT)
            <= FFN_VTCM_BUDGET,
            "ffn_mega_kernel: the phase-B working set overflows the arena",
        )
        var tok_lo = min(core * pb_per_core, num_tokens)
        var tok_hi = min((core + 1) * pb_per_core, num_tokens)
        _ffn_combine_phase_b[dtype, TOP_K, dtype, NUM_LANES, NUM_SPLIT](
            thread_id,
            is_dma,
            is_lane,
            lane,
            partials,
            restore_token_order,
            router_w,
            C_dev,
            tok_lo,
            tok_hi,
            hidden,
            pb_tb,
            vt.a_cr(0),
            num_tokens * TOP_K * hidden * 2,
        )

    tr.finish()


def ffn_mega_check[
    B_MXFP6: Bool
](
    hidden: Int,
    moe_dim: Int,
    KC1: Int,
    NCg: Int,
    NCgu: Int,
    num_total_experts: Int,
    total_tokens: Int,
) raises:
    """Raises if `ffn_mega_kernel` can't run at this tile point: the checks
    every launch makes, on the host or before a device entry point runs."""
    if hidden % KC1 != 0:
        # A ragged `KC1` is tiled correctly by the k-loop's own clamp and
        # zero-fill, but under MXFP6 the remainder must itself be a whole
        # number of chunks.
        comptime if B_MXFP6:
            if hidden % 128 != 0:
                raise Error(
                    "ffn_mega_check: hidden (",
                    hidden,
                    ") must be a multiple of 128 for a ragged KC1 (",
                    KC1,
                    ") tail under B_MXFP6",
                )
    if _round_up(moe_dim, 64) != NCg:
        raise Error(
            "ffn_mega_check: NCg (",
            NCg,
            ") must be moe_dim (",
            moe_dim,
            ") rounded up to 64",
        )
    if 2 * _round_up(moe_dim, 32) != NCgu:
        raise Error(
            "ffn_mega_check: NCgu (",
            NCgu,
            ") must be 2 * round32(moe_dim) (",
            2 * _round_up(moe_dim, 32),
            ")",
        )
    if num_total_experts > FFN_MAX_EXPERT_SLOTS or num_total_experts < 1:
        raise Error(
            "ffn_mega_check: expert slots (",
            num_total_experts,
            ") outside [1, ",
            FFN_MAX_EXPERT_SLOTS,
            "]",
        )
    if total_tokens < 1:
        raise Error("ffn_mega_check: total_tokens must be positive")


@inline(.always)
def _ffn_weight_strides[
    B_MXFP6: Bool, B_MXFP4: Bool, B_MXFP8: Bool
](hidden: Int, moe_dim: Int) -> Tuple[Int, Int]:
    """Returns the per-expert byte strides `(gate_up, down)` into `W_gu_dev`
    and `W_dn_dev` (`Wgu = W_gu_dev + expert_id * gu_stride_bytes`,
    `ffn_mega_kernel`).

    fp16: the plain `[2*moe_dim, hidden]`/`[hidden, moe_dim]` element count.
    `B_MXFP6`: the packed-crouton grid's compressed byte size instead,
    `w_gate_up` at `(N=2*leg, K=hidden)` and `w_down` at `(N=hidden,
    K=moe_dim)` (`FFNMegaMoEMxfp6Op`'s docstring, `registrations.mojo`). The
    fp16 stride under `B_MXFP6` addresses every expert past the first at the
    wrong byte offset, which faults the device with "MXFP6 block scale
    outside the range the folded grid factor covers".
    """
    comptime if B_MXFP6:
        comptime CHUNK_BYTES = ffn_chunk_bytes[B_MXFP4, B_MXFP8]
        var leg = _round_up(moe_dim, 32)
        return (
            ceildiv(2 * leg, 32) * ceildiv(hidden, 128) * CHUNK_BYTES,
            ceildiv(hidden, 32) * ceildiv(moe_dim, 128) * CHUNK_BYTES,
        )
    else:
        return (2 * moe_dim * hidden * 2, hidden * moe_dim * 2)


@inline(.always)
def ffn_mega_device[
    dtype: DType,
    //,
    loss_scale_recip: Int,
    B_MXFP6: Bool = False,
    act: ffn_act_type = ffn_gelu_tanh,
    B_MXFP4: Bool = False,
    B_MXFP8: Bool = False,
    INTERLEAVED: Bool = False,
    GATE_UP_BIAS: Bool = False,
](
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    W_gate_up: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    W_down: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    moe_dim: Int,
    MC: Int,
    KC1: Int,
    NC2: Int,
    NCg: Int,
    NCgu: Int,
    NC1: Int,
    ARB: Int,
    A_STAGES: Int,
    BD_SLOTS: Int,
    HMX_STRIPS: Int,
    num_cores: Int,
    remap_roles: Bool = False,
    gu_bias: Optional[Pointer[Scalar[dtype], MutUnsafeAnyOrigin]] = None,
):
    """Runs `ffn_mega_kernel` without the fused combine, on this core's
    threads. `ffn_mega_dispatch`'s launch and the `moe.ffn.mega.mxfp6`
    device entry point both call it, so the two run the same body.
    `remap_roles` is `ffn_mega_kernel`'s thread layout switch; both layouts
    give the same bytes.

    The caller has passed `ffn_mega_check` at this tile point.
    """
    var strides = _ffn_weight_strides[B_MXFP6, B_MXFP4, B_MXFP8](
        hidden, moe_dim
    )
    # The combine operands are never dereferenced without `FUSE_COMBINE`;
    # the kernel's signature is shared, so stand-ins are passed.
    ffn_mega_kernel[
        dtype,
        loss_scale_recip,
        FUSE_COMBINE=False,
        TOP_K=1,
        B_MXFP6=B_MXFP6,
        act=act,
        B_MXFP4=B_MXFP4,
        B_MXFP8=B_MXFP8,
        INTERLEAVED=INTERLEAVED,
        GATE_UP_BIAS=GATE_UP_BIAS,
    ](
        A.unsafe_bitcast[UInt8](),
        W_gate_up.unsafe_bitcast[UInt8](),
        W_down.unsafe_bitcast[UInt8](),
        C.unsafe_bitcast[UInt8](),
        expert_start_indices,
        expert_ids,
        num_total_experts,
        hidden,
        moe_dim,
        MC,
        KC1,
        NC2,
        NCg,
        NCgu,
        NC1,
        ARB,
        A_STAGES,
        BD_SLOTS,
        HMX_STRIPS,
        strides[0],
        strides[1],
        num_cores,
        C.unsafe_bitcast[UInt8](),
        C,
        expert_start_indices,
        0,
        0,
        0,
        expert_start_indices,
        0,
        0,
        remap_roles,
        gu_bias,
    )


def _ffn_mega_launch[
    dtype: DType,
    //,
    loss_scale_recip: Int,
    num_cores: Int,
    FUSE_COMBINE: Bool,
    TOP_K: Int,
    B_MXFP6: Bool = False,
    A_LOAD: Int = FFN_A_LOAD_PERMUTED,
    NUM_SPLIT: Int = 1,
    act: ffn_act_type = ffn_gelu_tanh,
    B_MXFP4: Bool = False,
    B_MXFP8: Bool = False,
](
    ctx: DeviceContext,
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    W_gate_up: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    W_down: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    moe_dim: Int,
    MC: Int,
    KC1: Int,
    NC2: Int,
    NCg: Int,
    NCgu: Int,
    NC1: Int,
    ARB: Int,
    A_STAGES: Int,
    BD_SLOTS: Int,
    HMX_STRIPS: Int,
    total_tokens: Int,
    partials: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    router_weight: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    num_tokens: Int,
    pb_per_core: Int,
    pb_tb: Int,
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    partials_rows: Int,
    pb_n_chan: Int,
) raises:
    """Validate the shared operands and enqueue `ffn_mega_kernel` with the
    fused combine's operands (`ffn_mega_combine_dispatch`).

    Every tile dimension is a runtime `Int`, so one compiled kernel body
    serves whatever shape the selector produces.
    """
    ffn_mega_check[B_MXFP6](
        hidden, moe_dim, KC1, NCg, NCgu, num_total_experts, total_tokens
    )

    var A_p = A.unsafe_bitcast[UInt8]()
    var W_gu_p = W_gate_up.unsafe_bitcast[UInt8]()
    var W_dn_p = W_down.unsafe_bitcast[UInt8]()
    var C_p = C.unsafe_bitcast[UInt8]()
    var esi = expert_start_indices
    var eids = expert_ids
    var num_exp = num_total_experts
    var hidden_ = hidden
    var moe_dim_ = moe_dim
    var mc_ = MC
    var kc1_ = KC1
    var nc2_ = NC2
    var ncg_ = NCg
    var ncgu_ = NCgu
    var nc1_ = NC1
    var arb_ = ARB
    var a_stages_ = A_STAGES
    var bd_slots_ = BD_SLOTS
    var hmx_strips_ = HMX_STRIPS
    var strides = _ffn_weight_strides[B_MXFP6, B_MXFP4, B_MXFP8](
        hidden, moe_dim
    )
    var gu_stride = strides[0]
    var dn_stride = strides[1]
    var ncm = num_cores
    var partials_p = partials.unsafe_bitcast[UInt8]()
    var w_p = router_weight
    var restore_p = restore_token_order
    var num_tokens_ = num_tokens
    var pb_per_core_ = pb_per_core
    var pb_tb_ = pb_tb
    var teo_p = token_expert_order
    var partials_rows_ = partials_rows
    var pb_n_chan_ = pb_n_chan

    @__allow_legacy_any_origin_fields
    def kernel() {
        var A_p,
        var W_gu_p,
        var W_dn_p,
        var C_p,
        var esi,
        var eids,
        var num_exp,
        var hidden_,
        var moe_dim_,
        var mc_,
        var kc1_,
        var nc2_,
        var ncg_,
        var ncgu_,
        var nc1_,
        var arb_,
        var a_stages_,
        var bd_slots_,
        var hmx_strips_,
        var gu_stride,
        var dn_stride,
        var ncm,
        var partials_p,
        var w_p,
        var restore_p,
        var num_tokens_,
        var pb_per_core_,
        var pb_tb_,
        var teo_p,
        var partials_rows_,
        var pb_n_chan_,
    }:
        ffn_mega_kernel[
            dtype,
            loss_scale_recip,
            FUSE_COMBINE=FUSE_COMBINE,
            TOP_K=TOP_K,
            B_MXFP6=B_MXFP6,
            A_LOAD=A_LOAD,
            NUM_SPLIT=NUM_SPLIT,
            act=act,
            B_MXFP4=B_MXFP4,
            B_MXFP8=B_MXFP8,
        ](
            A_p,
            W_gu_p,
            W_dn_p,
            C_p,
            esi,
            eids,
            num_exp,
            hidden_,
            moe_dim_,
            mc_,
            kc1_,
            nc2_,
            ncg_,
            ncgu_,
            nc1_,
            arb_,
            a_stages_,
            bd_slots_,
            hmx_strips_,
            gu_stride,
            dn_stride,
            ncm,
            partials_p,
            w_p,
            restore_p,
            num_tokens_,
            pb_per_core_,
            pb_tb_,
            teo_p,
            partials_rows_,
            pb_n_chan_,
        )

    var func = ctx.compile_closure[type_of(kernel)]()
    ctx.enqueue_closure(
        func, kernel, grid_dim=Dim(num_cores), block_dim=Dim(NPU_ALL_THREADS)
    )


def ffn_mega_dispatch[
    dtype: DType,
    //,
    loss_scale_recip: Int,
    num_cores: Int = FFN_NUM_CORES,
    B_MXFP6: Bool = False,
    act: ffn_act_type = ffn_gelu_tanh,
    B_MXFP4: Bool = False,
    B_MXFP8: Bool = False,
](
    ctx: DeviceContext,
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    W_gate_up: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    W_down: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    moe_dim: Int,
    total_tokens: Int,
    MC: Int,
    KC1: Int,
    NC2: Int,
    NCg: Int,
    NCgu: Int,
    HMX_STRIPS: Int = -1,
    NC1: Int = -1,
    ARB: Int = -1,
    A_STAGES: Int = -1,
    BD_SLOTS: Int = -1,
    remap_roles: Bool = False,
) raises:
    """Builds and enqueues `ffn_mega_kernel` at one runtime tile point.

    `A` is `[total_tokens, hidden]`, `W_gate_up` is `[E, 2*moe_dim, hidden]`
    (gate rows first), `W_down` is `[E, hidden, moe_dim]`, `C` is
    `[total_tokens, hidden]`. `NCgu` is the combined gate+up width, always
    `2 * round32(moe_dim)`. `expert_start_indices` (`E + 1`) and
    `expert_ids` (`E`) follow `matmul.grouped.ragged`'s conventions
    (inactive slot: id -1, empty span).

    Every tile dimension is a runtime `Int`. The `-1` defaults resolve to
    the single-n1-pass shape below, so a caller may pin only the tile dims
    it cares about. `remap_roles` selects the thread layout that the
    `moe.ffn.mega.mxfp6` device entry point runs.
    """
    var hmx_strips = HMX_STRIPS
    if hmx_strips < 0:
        hmx_strips = min(FFN_HMX_STRIPS, MC // 32)
    # A negative value means "one n1 pass", i.e. the whole gate|up width at
    # once, which is what a caller that pins only the legacy tile dims wants.
    var nc1 = NC1 if NC1 > 0 else NCgu // 2
    var arb = ARB if ARB > 0 else min(FFN_PROLOGUE_ROWS, MC)
    var a_stages = A_STAGES if A_STAGES > 0 else 2
    var bd_slots = BD_SLOTS if BD_SLOTS > 0 else 2
    ffn_mega_check[B_MXFP6](
        hidden, moe_dim, KC1, NCg, NCgu, num_total_experts, total_tokens
    )

    var A_p = A
    var W_gu_p = W_gate_up
    var W_dn_p = W_down
    var C_p = C
    var esi = expert_start_indices
    var eids = expert_ids
    var num_exp = num_total_experts
    var hidden_ = hidden
    var moe_dim_ = moe_dim
    var mc_ = MC
    var kc1_ = KC1
    var nc2_ = NC2
    var ncg_ = NCg
    var ncgu_ = NCgu
    var ncm = num_cores

    @__allow_legacy_any_origin_fields
    def kernel() {
        var A_p,
        var W_gu_p,
        var W_dn_p,
        var C_p,
        var esi,
        var eids,
        var num_exp,
        var hidden_,
        var moe_dim_,
        var mc_,
        var kc1_,
        var nc2_,
        var ncg_,
        var ncgu_,
        var nc1,
        var arb,
        var a_stages,
        var bd_slots,
        var hmx_strips,
        var ncm,
        var remap_roles,
    }:
        ffn_mega_device[
            loss_scale_recip,
            B_MXFP6=B_MXFP6,
            act=act,
            B_MXFP4=B_MXFP4,
            B_MXFP8=B_MXFP8,
        ](
            A_p,
            W_gu_p,
            W_dn_p,
            C_p,
            esi,
            eids,
            num_exp,
            hidden_,
            moe_dim_,
            mc_,
            kc1_,
            nc2_,
            ncg_,
            ncgu_,
            nc1,
            arb,
            a_stages,
            bd_slots,
            hmx_strips,
            ncm,
            remap_roles,
        )

    var func = ctx.compile_closure[type_of(kernel)]()
    ctx.enqueue_closure(
        func, kernel, grid_dim=Dim(num_cores), block_dim=Dim(NPU_ALL_THREADS)
    )


def ffn_mega_combine_dispatch[
    dtype: DType,
    //,
    TOP_K: Int,
    loss_scale_recip: Int,
    num_cores: Int = FFN_NUM_CORES,
    B_MXFP6: Bool = False,
    A_LOAD: Int = FFN_A_LOAD_PERMUTED,
    act: ffn_act_type = ffn_gelu_tanh,
    B_MXFP4: Bool = False,
    B_MXFP8: Bool = False,
](
    ctx: DeviceContext,
    A: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    W_gate_up: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    W_down: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    C: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    partials: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    moe_dim: Int,
    MC: Int,
    KC1: Int,
    NC2: Int,
    NCg: Int,
    NCgu: Int,
    num_tokens: Int,
    partials_rows: Int,
    HMX_STRIPS: Int = -1,
    NC1: Int = -1,
    ARB: Int = -1,
    A_STAGES: Int = -1,
    BD_SLOTS: Int = -1,
) raises:
    """`ffn_mega_dispatch` with the un-permute gather and `moe.combine`
    absorbed (`FUSE_COMBINE`).

    `A` is the expert-sorted `[num_tokens * TOP_K, hidden]`, or `x` itself,
    `[num_tokens, hidden]`, when `A_LOAD` is a gather mode; the kernel then
    reads its rows through `token_expert_order`. `C` the combined
    `[num_tokens, hidden]`, `router_weight` `[num_tokens, TOP_K]` as
    `moe.create.indices` and the router produce them. `partials` a
    `[partials_rows, hidden]` scratch of at least `num_tokens * TOP_K` rows,
    `restore_token_order` `[num_tokens * TOP_K]` (token-major slot ->
    expert-sorted row); the phase-B partition (`ffn_combine_plan`) is sized
    against the arena span phase B overlays.

    When the routed rows leave cores idle the kernel splits each expert's
    `moe_dim` into `NUM_SPLIT` slices, one `[num_tokens * TOP_K, hidden]`
    plane of `partials` each. The count is capped by the planes `partials`
    holds, by the slice granules in `moe_dim` and by the instantiated
    counts (powers of two up to `num_cores // TOP_K`); `NUM_SPLIT == 1` is
    the unsplit kernel.

    `B_MXFP6` is set for every MX fixed grid; `B_MXFP4` / `B_MXFP8` (with it)
    select the MXFP4 / MXFP8 width. The defaults are today's behaviour.

    `MC`/`KC1`/`NC2`/`NCg`/`NCgu` are runtime `Int`s; `HMX_STRIPS`'s sentinel
    default (`-1`) resolves to `min(FFN_HMX_STRIPS, MC // 32)`, the same
    formula `ffn_mega_dispatch`'s own default computes at runtime.
    """
    if num_tokens < 1:
        raise Error("ffn_mega_combine_dispatch: num_tokens must be positive")
    if partials_rows < num_tokens * TOP_K:
        raise Error(
            "ffn_mega_combine_dispatch: partials_rows (",
            partials_rows,
            ") must be at least num_tokens * TOP_K (",
            num_tokens * TOP_K,
            ")",
        )
    var hmx_strips = HMX_STRIPS
    if hmx_strips < 0:
        hmx_strips = min(FFN_HMX_STRIPS, MC // 32)
    # A negative value means "one n1 pass", i.e. the whole gate|up width at
    # once, which is what a caller that pins only the legacy tile dims wants.
    var nc1 = NC1 if NC1 > 0 else NCgu // 2
    var arb = ARB if ARB > 0 else min(FFN_PROLOGUE_ROWS, MC)
    var a_stages = A_STAGES if A_STAGES > 0 else 2
    var bd_slots = BD_SLOTS if BD_SLOTS > 0 else 2
    # Phase B overlays everything from `A_cr` on, which `FFNArena` places
    # after the table and the activation output.
    var off_phase_b = FFNArena(
        FFNTileShape(
            mc=MC,
            kc1=KC1,
            nc1=nc1,
            nc2=NC2,
            ncg=NCg,
            ncgu=NCgu,
            arb=arb,
            a_stages=a_stages,
            bd_slots=bd_slots,
            hmx_strips=hmx_strips,
            mxfp6=B_MXFP6,
            mxfp4=B_MXFP4,
            mxfp8=B_MXFP8,
        ),
        hidden,
    ).off_a_cr
    # Split each expert num_cores // (TOP_K * num_tokens) ways when that is
    # above 1, so fewer routed rows than cores still fill them.
    var num_split = max(1, num_cores // (TOP_K * num_tokens))
    # Capped by the partials planes and the slice granules, then rounded
    # down to an instantiated power of two.
    num_split = min(
        num_split,
        partials_rows // (num_tokens * TOP_K),
        ceildiv(
            moe_dim,
            FFN_SLICE_GRANULE_MXFP6 if B_MXFP6 else FFN_SLICE_GRANULE,
        ),
    )
    var split = 1
    while 2 * split <= num_split:
        split *= 2
    var per_core = 0
    var tb = 0
    var n_chan = 1
    ffn_combine_plan[TOP_K](
        num_tokens,
        hidden,
        num_cores,
        FFN_VTCM_BUDGET - off_phase_b,
        per_core,
        tb,
        split,
    )
    comptime MAX_SPLIT_LOG2 = _log2_floor(max(1, num_cores // TOP_K))
    comptime for i in range(MAX_SPLIT_LOG2 + 1):
        if split == 1 << i:
            _ffn_mega_launch[
                loss_scale_recip=loss_scale_recip,
                num_cores=num_cores,
                FUSE_COMBINE=True,
                TOP_K=TOP_K,
                B_MXFP6=B_MXFP6,
                A_LOAD=A_LOAD,
                NUM_SPLIT=1 << i,
                act=act,
                B_MXFP4=B_MXFP4,
                B_MXFP8=B_MXFP8,
            ](
                ctx,
                A,
                W_gate_up,
                W_down,
                C,
                expert_start_indices,
                expert_ids,
                num_total_experts,
                hidden,
                moe_dim,
                MC,
                KC1,
                NC2,
                NCg,
                NCgu,
                nc1,
                arb,
                a_stages,
                bd_slots,
                hmx_strips,
                num_tokens * TOP_K,
                partials,
                router_weight,
                restore_token_order,
                num_tokens,
                per_core,
                tb,
                token_expert_order,
                partials_rows,
                n_chan,
            )


def ffn_mega_combine_body_fits[
    TOP_K: Int
](
    num_cores: Int,
    num_total_experts: Int,
    num_tokens: Int,
    hidden: Int,
    moe_dim: Int,
) -> Bool:
    """Whether `ffn_mega_combine_body` runs at this shape: a tile point
    fits, `ffn_mega_check` passes at it, and the unsplit combine plan has a
    tile."""
    var total_tokens = num_tokens * TOP_K
    var found = ffn_find_tile(hidden, moe_dim, total_tokens, True)
    if not found:
        return False
    var cfg = found.value()
    try:
        ffn_mega_check[True](
            hidden,
            moe_dim,
            cfg.kc1,
            cfg.ncg,
            cfg.ncgu,
            num_total_experts,
            total_tokens,
        )
    except:
        return False
    var plan = ffn_combine_plan_dims[TOP_K](
        num_tokens,
        hidden,
        num_cores,
        FFN_VTCM_BUDGET - FFNArena(cfg, hidden).off_a_cr,
    )
    return plan[1] >= 1


@inline(.always)
def ffn_mega_combine_body[
    TOP_K: Int,
    loss_scale_recip: Int,
    num_cores: Int,
    act: ffn_act_type = ffn_gelu_tanh,
](
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    W_gate_up: DMAPointer[UInt8, _],
    W_down: DMAPointer[UInt8, _],
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    partials: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    moe_dim: Int,
    num_tokens: Int,
):
    """`ffn_mega_combine_dispatch` over MXFP6 weights as a phase of a
    running kernel: the same tile point and combine plan, computed on the
    device, and always the unsplit kernel. The dispatch also picks it once
    `num_tokens * TOP_K >= num_cores`; below that some cores stay idle.
    `partials` holds `num_tokens * TOP_K` rows. The caller has passed
    `ffn_mega_combine_body_fits`."""
    var total_tokens = num_tokens * TOP_K
    var cfg = ffn_find_tile(hidden, moe_dim, total_tokens, True).value()
    var plan = ffn_combine_plan_dims[TOP_K](
        num_tokens,
        hidden,
        num_cores,
        FFN_VTCM_BUDGET - FFNArena(cfg, hidden).off_a_cr,
    )
    var strides = _ffn_weight_strides[True, False, False](hidden, moe_dim)
    ffn_mega_kernel[
        DType.float16,
        loss_scale_recip,
        FUSE_COMBINE=True,
        TOP_K=TOP_K,
        B_MXFP6=True,
        act=act,
    ](
        A.unsafe_bitcast[UInt8](),
        W_gate_up,
        W_down,
        C.unsafe_bitcast[UInt8](),
        expert_start_indices,
        expert_ids,
        num_total_experts,
        hidden,
        moe_dim,
        cfg.mc,
        cfg.kc1,
        cfg.nc2,
        cfg.ncg,
        cfg.ncgu,
        cfg.nc1,
        cfg.arb,
        cfg.a_stages,
        cfg.bd_slots,
        cfg.hmx_strips,
        strides[0],
        strides[1],
        num_cores,
        partials.unsafe_bitcast[UInt8](),
        router_weight,
        restore_token_order,
        num_tokens,
        plan[0],
        plan[1],
        token_expert_order,
        total_tokens,
        1,
        # The caller's other phases run vector code on threads 0-3, and a
        # 4-lane core has four HVX contexts, so the lanes must be there too.
        remap_roles=True,
    )
