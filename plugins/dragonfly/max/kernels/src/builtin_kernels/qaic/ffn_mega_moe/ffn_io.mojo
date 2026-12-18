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
# Dragonfly Fused FFN MoE Mega Kernel IO

from std.math import ceildiv
from qaic_max.qshim import (
    QShim2DUdmaDescAttrs,
    QShimUdmaDescCommonAttrs,
    qshim_2d_udma_submit,
    qshim_linear_udma_submit,
    qshim_udma_wait,
    to_aic_jit_ptr,
)

from qaic_max.sync import sync_threads
from qaic_max.target import dma_thread_id

from .ffn_vector import (
    FFN_CHUNK_ROWS,
    FFN_CONVERT_MASK,
    FFN_NUM_LANES,
    _ffn_crouton_to_rm_hvx,
)
from ..matmul.epilogue import matmul_no_epilogue
from qaic_max.dma import DMAOps
from ..matmul.matmul_universal_impl import (
    _dma_a_tile_generic,
    _dma_b,
)
from .ffn_vtcm import ffn_chunk_bytes

comptime FFN_DMA_TID: Int = (0 if FFN_NUM_LANES == 4 else dma_thread_id())
comptime UDMA_2D_FIELD_MAX: UInt32 = 65535

# How the fused combine reads its activations (`A_LOAD`). `PERMUTED`: `A` is
# the graph's expert-sorted copy of `x`, one 2D descriptor per row block.
# The two gather modes read `x` itself through `token_expert_order`, one
# linear descriptor per row; `GATHER_RING` keeps at most
# `FFN_GATHER_RING_DEPTH` rows in flight and waits each, `GATHER_BATCH`
# submits every row of a block and takes a handle on the last only, which
# is an ordering point so that handle covers the whole block.
comptime FFN_A_LOAD_PERMUTED: Int = 0
comptime FFN_A_LOAD_GATHER_RING: Int = 1
comptime FFN_A_LOAD_GATHER_BATCH: Int = 2
comptime FFN_GATHER_RING_DEPTH: Int = 4

# `_dma_b`'s fixed-grid chunk-K unit, named so the up-leg addressing below
# does not repeat a bare literal.
comptime _FFN_MXFP6_CHUNK_K: Int = 128


@inline(.always)
def _clamp(x: Int, lo: Int, hi: Int) -> Int:
    return min(max(x, lo), hi)


@inline(.always)
def _ffn_issue_store_deferred(
    thread_id: UInt32,
    pad: Pointer[UInt8, MutUnsafeAnyOrigin],
    C_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    row_base: Int,
    col_start: Int,
    rows_real: Int,
    nc_curr: Int,
    nc_real: Int,
    N_real: Int,
    want_handle: Bool,
) -> UInt32:
    """Submits (never waits) the C store of `rows_real` real rows of `pad`.

    2D-fits-16-bit fast path (one `qshim_2d_udma_submit`, `require_handle=
    want_handle`) when height/width/both strides fit `QShim2DUdmaDescAttrs`'s
    16-bit fields, mirroring `DMAOps.submit_2d`'s overflow check; else a per-row
    1D fallback (`qshim_linear_udma_submit`), `require_handle=False` for
    every row except the last, which gets `want_handle` (so a caller that
    wants a waitable handle gets exactly one, on the last row).

    Unlike `DMAOps.submit_2d`, this NEVER waits internally — not even on the 1D
    fallback's non-last rows. Deferred-wait store pipelining (Step B/C) needs
    a handle it can wait on its own schedule; a windowed wait ring here would
    defeat that, and the NSP driver accepts an unbounded number of
    outstanding no-handle descriptors. The 2D path's single descriptor has
    no ordering requirement (`common_attrs` unset); the 1D fallback makes
    its last row an ordering point (order bit 1, as
    `DMAOps._descriptor_order` does for a split copy), so the one handle
    it returns covers every earlier row.
    """
    var width_bytes = UInt32(nc_real * 2)
    var src_stride_bytes = UInt32(nc_curr * 2)
    var dst_stride_bytes = UInt32(N_real * 2)
    var dst = C_dev.unsafe_offset((row_base * N_real + col_start) * 2)

    if (
        UInt32(rows_real) <= UDMA_2D_FIELD_MAX
        and width_bytes <= UDMA_2D_FIELD_MAX
        and src_stride_bytes <= UDMA_2D_FIELD_MAX
        and dst_stride_bytes <= UDMA_2D_FIELD_MAX
    ):
        var height_width = (width_bytes << 16) | UInt32(rows_real)
        var dest_stride_src_stride = (src_stride_bytes << 16) | dst_stride_bytes
        var attrs = QShim2DUdmaDescAttrs[](
            desc_type_reserved=0,
            height_width=height_width,
            dest_stride_src_stride=dest_stride_src_stride,
            reserved=0,
            common_attrs={},
        )
        var status: UInt32 = 0
        var h = qshim_2d_udma_submit(
            thread_id,
            to_aic_jit_ptr(pad),
            to_aic_jit_ptr(dst),
            Pointer(to=attrs),
            want_handle,
            Pointer(to=status),
        )
        debug_assert[assert_mode="safe"](
            status == 0, "ffn_moe: 2D store submit failed"
        )
        return h

    # Per-row 1D fallback: only N_real*2 (dst_stride_bytes) can overflow in
    # practice (a raw N_real > 32767 fp16 elements, e.g. gate_up's fused
    # N=43008) — mirrors `_dma_b`'s row-major branch.
    var h: UInt32 = 0
    for r in range(rows_real):
        var last = r == rows_real - 1
        var common_attrs = QShimUdmaDescCommonAttrs(
            order_and_reserved=UInt32(1) if last else UInt32(0)
        )
        var status: UInt32 = 0
        h = qshim_linear_udma_submit(
            thread_id,
            to_aic_jit_ptr(pad.unsafe_offset(r * Int(src_stride_bytes))),
            width_bytes,
            to_aic_jit_ptr(dst.unsafe_offset(r * Int(dst_stride_bytes))),
            Pointer(to=common_attrs),
            want_handle and last,
            Pointer(to=status),
        )
        debug_assert[assert_mode="safe"](
            status == 0, "ffn_moe: 1D store submit failed"
        )
    return h


@inline(.always)
def _ffn_load_expert_table(
    thread_id: UInt32,
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    starts_dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    ids_dst: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """Stage the expert table into VTCM and wait for it. Every thread reads it
    through `FFNScheduler`, so it has to land before the caller's barrier."""
    var h_starts = DMAOps.submit_linear(
        thread_id,
        expert_start_indices.unsafe_bitcast[UInt8](),
        UInt32((num_total_experts + 1) * 4),
        starts_dst,
        True,
        0,
    )
    var h_ids = DMAOps.submit_linear(
        thread_id,
        expert_ids.unsafe_bitcast[UInt8](),
        UInt32(num_total_experts * 4),
        ids_dst,
        True,
        0,
    )
    _ = qshim_udma_wait(h_starts)
    _ = qshim_udma_wait(h_ids)


@inline(.always)
def _ffn_issue_a(
    thread_id: UInt32,
    A_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    row_base: Int,
    k: Int,
    blk: Int,
    ARB: Int,
    mc_real: Int,
    KC1: Int,
    hidden: Int,
) -> UInt32:
    """Issues (never waits) row block `blk` of A's k-tile `k`, `ARB` rows."""
    var rows = _clamp(mc_real - blk * ARB, 0, ARB)
    if rows <= 0:
        return 0
    return _dma_a_tile_generic(
        thread_id, A_dev, dst, row_base + blk * ARB, k, rows, KC1, hidden
    )


@inline(.always)
def _ffn_load_row_window(
    thread_id: UInt32,
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_base: Int,
    mc_real: Int,
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """Stages `token_expert_order[row_base : +mc_real]` into VTCM and waits
    for it: the gathered A loads build their descriptors from it."""
    var h = DMAOps.submit_linear(
        thread_id,
        token_expert_order.unsafe_offset(row_base).unsafe_bitcast[UInt8](),
        UInt32(mc_real * 4),
        dst,
        True,
        0,
    )
    _ = qshim_udma_wait(h)


@inline(.always)
def _ffn_issue_a_gathered[
    A_LOAD: Int,
    TOP_K: Int,
](
    thread_id: UInt32,
    x_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    row_window: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    k: Int,
    blk: Int,
    ARB: Int,
    mc_real: Int,
    KC1: Int,
    hidden: Int,
) -> UInt32:
    """Issues row block `blk` of A's k-tile `k` as `_ffn_issue_a` does, but
    reading `x` directly: unit row `r` of the block is `x` row
    `row_window[blk * ARB + r] // TOP_K`, landing at the row stride the
    permuted load produces. Returns the handle of the
    last row (the earlier ones are waited here under `GATHER_RING`; under
    `GATHER_BATCH` the last row is an ordering point, so its handle covers
    them)."""
    var rows = _clamp(mc_real - blk * ARB, 0, ARB)
    if rows <= 0:
        return 0
    var width = UInt32(_clamp(hidden - k * KC1, 0, KC1) * 2)
    var col_off = k * KC1 * 2
    var slots = row_window.unsafe_bitcast[UInt32]().unsafe_offset(blk * ARB)
    var h: UInt32 = 0
    comptime if A_LOAD == FFN_A_LOAD_GATHER_RING:
        var handles = Array[UInt32, FFN_GATHER_RING_DEPTH](fill=UInt32(0))
        for r in range(rows):
            if r >= FFN_GATHER_RING_DEPTH:
                _ = qshim_udma_wait(handles[r % FFN_GATHER_RING_DEPTH])
            var src_row = Int(slots.unsafe_offset(r)[]) // TOP_K
            h = DMAOps.submit_linear(
                thread_id,
                x_dev.unsafe_offset(src_row * hidden * 2 + col_off),
                width,
                dst.unsafe_offset(r * KC1 * 2),
                True,
                0,
            )
            handles[r % FFN_GATHER_RING_DEPTH] = h
        for r in range(max(rows - FFN_GATHER_RING_DEPTH, 0), rows - 1):
            _ = qshim_udma_wait(handles[r % FFN_GATHER_RING_DEPTH])
    else:
        comptime assert (
            A_LOAD == FFN_A_LOAD_GATHER_BATCH
        ), "_ffn_issue_a_gathered: not a gather mode"
        for r in range(rows):
            var src_row = Int(slots.unsafe_offset(r)[]) // TOP_K
            h = DMAOps.submit_linear(
                thread_id,
                x_dev.unsafe_offset(src_row * hidden * 2 + col_off),
                width,
                dst.unsafe_offset(r * KC1 * 2),
                r == rows - 1,
                UInt32(1) if r == rows - 1 else UInt32(0),
            )
    return h


@inline(.always)
def _ffn_issue_bgu[
    B_MXFP6: Bool = False,
    B_MXFP4: Bool = False,
    B_MXFP8: Bool = False,
    INTERLEAVED: Bool = False,
](
    thread_id: UInt32,
    Wgu: ImmPointer[UInt8, _],
    dst: MutPointer[UInt8, _],
    n1: Int,
    k: Int,
    NC1: Int,
    KC1: Int,
    hidden: Int,
    moe_dim: Int,
    leg: Int,
    mut h_g: UInt32,
    mut h_u: UInt32,
):
    """Issues (never waits) the gate and up tiles of n1-pass `n1`, k-tile `k`.

    Both land in one zone, gate at `+0` and up one tile further in. The up
    leg is the same tile of a base shifted past the gate rows, so a narrow
    `NC1` indexes it with the same `n1` the gate uses.

    With `INTERLEAVED`, gate row `j` is the expert's row `2j` and up row `j`
    is row `2j + 1`. Each leg then reads every other row, and both still land
    as the `[gate | up]` zone the rest of the body expects.
    """
    var n_real = leg if B_MXFP6 else moe_dim
    if n1 * NC1 >= n_real:
        h_g = 0
        h_u = 0
        return
    comptime if INTERLEAVED:
        comptime assert not B_MXFP6, "interleaved gate/up rows are fp16 only"
        var row0 = n1 * NC1
        var height = min(NC1, moe_dim - row0)
        var kc_valid = max(min(KC1, hidden - k * KC1), 0)
        var gate_src = Wgu.unsafe_offset((2 * row0 * hidden + k * KC1) * 2)
        h_g = DMAOps.submit_2d(
            thread_id,
            gate_src,
            dst,
            UInt32(height),
            UInt32(kc_valid * 2),
            UInt32(KC1 * 2),
            UInt32(2 * hidden * 2),
            0,
        )
        h_u = DMAOps.submit_2d(
            thread_id,
            gate_src.unsafe_offset(hidden * 2),
            dst.unsafe_offset(NC1 * KC1 * 2),
            UInt32(height),
            UInt32(kc_valid * 2),
            UInt32(KC1 * 2),
            UInt32(2 * hidden * 2),
            0,
        )
        return
    var up_src_off: Int
    var up_dst_off: Int
    comptime if B_MXFP6:
        up_src_off = (
            (leg // 32)
            * ceildiv(hidden, _FFN_MXFP6_CHUNK_K)
            * ffn_chunk_bytes[B_MXFP4, B_MXFP8]
        )
        up_dst_off = (
            ceildiv(KC1, _FFN_MXFP6_CHUNK_K)
            * (NC1 // 32)
            * ffn_chunk_bytes[B_MXFP4, B_MXFP8]
        )
    else:
        up_src_off = moe_dim * hidden * 2
        up_dst_off = NC1 * KC1 * 2
    h_g = _dma_b[
        True,
        False,
        B_MXFP6 and not B_MXFP4 and not B_MXFP8,
        B_MXFP6,
        B_MXFP4,
        B_MXFP8,
    ](True, thread_id, Wgu, k, n1, KC1, NC1, hidden, n_real, dst)
    h_u = _dma_b[
        True,
        False,
        B_MXFP6 and not B_MXFP4 and not B_MXFP8,
        B_MXFP6,
        B_MXFP4,
        B_MXFP8,
    ](
        True,
        thread_id,
        Wgu.unsafe_offset(up_src_off),
        k,
        n1,
        KC1,
        NC1,
        hidden,
        n_real,
        dst.unsafe_offset(up_dst_off),
    )


@inline(.always)
def _ffn_issue_bd[
    B_MXFP6: Bool = False,
    B_MXFP4: Bool = False,
    B_MXFP8: Bool = False,
](
    thread_id: UInt32,
    Wd: ImmPointer[UInt8, _],
    dst: MutPointer[UInt8, _],
    n3: Int,
    hidden: Int,
    moe_dim: Int,
    NC2: Int,
    NCg: Int,
) -> UInt32:
    """Issues (never waits) stage-3 weight tile `n3`: rows `[n3*NC2, +NC2)` of
    the expert's `[hidden, moe_dim]` down weight, clamped to `hidden`, packed
    at row stride `NCg`. DMA thread only.
    """
    return _dma_b[
        True,
        False,
        B_MXFP6 and not B_MXFP4 and not B_MXFP8,
        B_MXFP6,
        B_MXFP4,
        B_MXFP8,
    ](True, thread_id, Wd, 0, n3, NCg, NC2, moe_dim, hidden, dst)


@inline(.always)
def _ffn_issue_bgu_slice[
    B_MXFP6: Bool = False,
    B_MXFP4: Bool = False,
    B_MXFP8: Bool = False,
](
    thread_id: UInt32,
    Wgu: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    n1: Int,
    k: Int,
    NC1: Int,
    KC1: Int,
    hidden: Int,
    moe_dim: Int,
    leg: Int,
    col_start: Int,
    cols: Int,
    mut h_g: UInt32,
    mut h_u: UInt32,
):
    """`_ffn_issue_bgu` over the `moe_dim` slice holding columns
    `[col_start, col_start + cols)` of each leg (`col_start` a multiple of
    32), `NC1` the slice's tile."""
    var n_real = ceildiv(cols, 32) * 32 if B_MXFP6 else cols
    if n1 * NC1 >= n_real:
        h_g = 0
        h_u = 0
        return
    var gate_src_off: Int
    var up_src_off: Int
    var up_dst_off: Int
    comptime if B_MXFP6:
        comptime CHUNK_BYTES = ffn_chunk_bytes[B_MXFP4, B_MXFP8]
        var tile_bytes = ceildiv(hidden, _FFN_MXFP6_CHUNK_K) * CHUNK_BYTES
        gate_src_off = (col_start // 32) * tile_bytes
        up_src_off = (leg // 32) * tile_bytes
        up_dst_off = (
            ceildiv(KC1, _FFN_MXFP6_CHUNK_K)
            * (NC1 // 32)
            * ffn_chunk_bytes[B_MXFP4, B_MXFP8]
        )
    else:
        gate_src_off = col_start * hidden * 2
        up_src_off = moe_dim * hidden * 2
        up_dst_off = NC1 * KC1 * 2
    var gate = Wgu.unsafe_offset(gate_src_off)
    h_g = _dma_b[
        True,
        False,
        B_MXFP6 and not B_MXFP4 and not B_MXFP8,
        B_MXFP6,
        B_MXFP4,
        B_MXFP8,
    ](True, thread_id, gate, k, n1, KC1, NC1, hidden, n_real, dst)
    h_u = _dma_b[
        True,
        False,
        B_MXFP6 and not B_MXFP4 and not B_MXFP8,
        B_MXFP6,
        B_MXFP4,
        B_MXFP8,
    ](
        True,
        thread_id,
        gate.unsafe_offset(up_src_off),
        k,
        n1,
        KC1,
        NC1,
        hidden,
        n_real,
        dst.unsafe_offset(up_dst_off),
    )


@inline(.always)
def _ffn_issue_bd_slice[
    B_MXFP6: Bool = False,
    B_MXFP4: Bool = False,
    B_MXFP8: Bool = False,
](
    thread_id: UInt32,
    Wd: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    n3: Int,
    hidden: Int,
    moe_dim: Int,
    NC2: Int,
    col_start: Int,
    cols: Int,
    kpad: Int,
) -> UInt32:
    """`_ffn_issue_bd` over the slice's contraction columns `[col_start,
    col_start + cols)`, packed at row stride `kpad`. Under `B_MXFP6` the
    slice starts on a chunk and the window is the `ceildiv(kpad, 128)`
    chunks from it, clamped to the expert's. DMA thread only.
    """
    comptime if B_MXFP6:
        var chunks_per_row = ceildiv(moe_dim, _FFN_MXFP6_CHUNK_K)
        comptime CHUNK_BYTES = ffn_chunk_bytes[B_MXFP4, B_MXFP8]
        var tile_bytes = chunks_per_row * CHUNK_BYTES
        var chunk_lo = col_start // _FFN_MXFP6_CHUNK_K
        var window = ceildiv(kpad, _FFN_MXFP6_CHUNK_K)
        var chunks = _clamp(chunks_per_row - chunk_lo, 0, window)
        var row_tile_lo = n3 * NC2 // 32
        var row_tiles = min(NC2 // 32, ceildiv(hidden, 32) - row_tile_lo)
        return DMAOps.submit_2d(
            thread_id,
            Wd.unsafe_offset(row_tile_lo * tile_bytes + chunk_lo * CHUNK_BYTES),
            dst,
            UInt32(row_tiles),
            UInt32(chunks * CHUNK_BYTES),
            UInt32(window * CHUNK_BYTES),
            UInt32(tile_bytes),
            0,
        )
    else:
        var row0 = n3 * NC2
        return DMAOps.submit_2d(
            thread_id,
            Wd.unsafe_offset((row0 * moe_dim + col_start) * 2),
            dst,
            UInt32(min(NC2, hidden - row0)),
            UInt32(cols * 2),
            UInt32(kpad * 2),
            UInt32(moe_dim * 2),
            0,
        )


@inline(.always)
def _ffn_tail[
    dtype: DType,
    FULL_TEAM: Bool,
    NUM_LANES: Int,
](
    C_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    acc: Pointer[UInt8, MutUnsafeAnyOrigin],
    rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    row_base: Int,
    col_start: Int,
    mc_curr: Int,
    mc_real: Int,
    nc_curr: Int,
    nc_real: Int,
    N_real: Int,
    thread_id: UInt32,
    is_hmx: Bool,
    is_lane: Bool,
    lane: UInt32,
    mut h_c: UInt32,
    mut pending: Bool,
    dma_tid: Int = FFN_DMA_TID,
):
    """One finished tile's chunked tail: unpack `acc` into row-major `rm`, the
    DMA thread storing the previous chunk (last handle in `h_c`/`pending`).
    Non-`FULL_TEAM`: the HMX thread stays out; `dma_tid` stores."""
    var participates: Bool
    comptime if FULL_TEAM:
        participates = is_lane
    else:
        participates = is_lane and not is_hmx
    var n_chunks = ceildiv(mc_real, FFN_CHUNK_ROWS)
    var prev_off = 0
    var prev_rows_real = 0
    for ci in range(n_chunks):
        var chunk_off = ci * FFN_CHUNK_ROWS
        var rows_cr = _clamp(mc_curr - chunk_off, 0, FFN_CHUNK_ROWS)
        var rows_real = _clamp(mc_real - chunk_off, 0, FFN_CHUNK_ROWS)
        var chunk_bytes = chunk_off * nc_curr * 2
        if participates:
            _ffn_crouton_to_rm_hvx[
                dtype, False, type_of(matmul_no_epilogue), NUM_LANES
            ](
                acc.unsafe_offset(chunk_bytes),
                rm.unsafe_offset(chunk_bytes),
                rows_cr,
                nc_curr,
                lane,
                matmul_no_epilogue,
                rows_real,
                nc_real,
                row_base + chunk_off,
                col_start,
            )
        if thread_id == UInt32(dma_tid) and ci >= 1:
            _ = _ffn_issue_store_deferred(
                thread_id,
                rm.unsafe_offset(prev_off * nc_curr * 2),
                C_dev,
                row_base + prev_off,
                col_start,
                prev_rows_real,
                nc_curr,
                nc_real,
                N_real,
                False,
            )
        comptime if FULL_TEAM:
            sync_threads(thread_id)
        else:
            sync_threads[Int(FFN_CONVERT_MASK)](thread_id)
        prev_off = chunk_off
        prev_rows_real = rows_real
    if thread_id == UInt32(dma_tid):
        h_c = _ffn_issue_store_deferred(
            thread_id,
            rm.unsafe_offset(prev_off * nc_curr * 2),
            C_dev,
            row_base + prev_off,
            col_start,
            prev_rows_real,
            nc_curr,
            nc_real,
            N_real,
            True,
        )
        pending = True


@inline(.always)
def _ffn_issue_tail_stores(
    thread_id: UInt32,
    rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    C_dev: Pointer[UInt8, MutUnsafeAnyOrigin],
    row_base: Int,
    col_start: Int,
    mc_real: Int,
    nc_curr: Int,
    nc_real: Int,
    N_real: Int,
    mut h_c: UInt32,
    mut pending: Bool,
):
    """Submits (never waits) the stores of a tile `_ffn_tail` unpacked into
    `rm`, one per chunk; the last keeps the handle in `h_c`/`pending`. DMA
    thread only, after the barrier that follows the unpack."""
    var n_chunks = ceildiv(mc_real, FFN_CHUNK_ROWS)
    for ci in range(n_chunks):
        var chunk_off = ci * FFN_CHUNK_ROWS
        var last = ci == n_chunks - 1
        var h = _ffn_issue_store_deferred(
            thread_id,
            rm.unsafe_offset(chunk_off * nc_curr * 2),
            C_dev,
            row_base + chunk_off,
            col_start,
            _clamp(mc_real - chunk_off, 0, FFN_CHUNK_ROWS),
            nc_curr,
            nc_real,
            N_real,
            last,
        )
        if last:
            h_c = h
            pending = True
