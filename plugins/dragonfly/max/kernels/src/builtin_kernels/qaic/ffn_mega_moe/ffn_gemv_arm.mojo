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
"""GEMV arm of the fused MXFP6 MoE FFN + combine, for decode.

`moe.ffn.mega.combine.mxfp6` routes a few-row launch here instead of the
HMX arm (`ffn_mega.mojo`). At decode every active expert holds one or two
routed rows, and the HMX arm pads each to a 32-row tile and expands every
weight tile to fp16 in VTCM before the engine sees it; the matrix engine is
then flat in M from 1 to 32. This arm reads the same packed grid with the
HVX GEMV (`gemv_mxfp6.mojo`), which never materializes fp16 weights, and
keeps the whole routed branch -- gate/up, activation, down, weighted
combine -- in one dispatch:

```text
P1  (expert, gate|up row-tile) units over the grouped GEMV
    (`grouped_gemv_mxfp6_kernel`): the expert-sorted `gate|up` rows land in
    a DDR scratch, one `[2 * leg]` row per routed row.
    global barrier
P2  every core stages the `gate|up` rows, builds `act = gelu(gate) * up`
    for each, then (token, down row-tile) units: the 32-column slice of
    the token's output is `sum_k router_w[t, k] * (act[row(t, k)] @
    W_down[expert(t, k)][tile])`, the down GEMV of each of the token's
    `TOP_K` experts weighted and summed in fp32 as it is produced.
```

Phase 2's unit is the token, not the expert, so the combine needs no
partials buffer, no un-permute gather and no second barrier: a unit owns
its output slice outright. Each expert's down tile is read once per token
routed to it, which at decode is once.

Numerics: the activation is the HMX arm's own `gelu_op(gate) * (up *
scale)` in fp16, and each expert's down result is rounded to fp16 before
the fp32 weighted sum, as the HMX arm's partials are. The GEMV's
accumulation order differs from the matrix engine's, so the two arms agree
to fp16 rounding, not to the bit (`test_ffn_mega_moe.mojo`).

Thread model: the four HVX threads compute; the fifth thread does nothing
but arrive at the cross-core barrier, which every launched thread must
join.

`B_MXFP4` swaps the weight format for the MXFP4 grid (`grouped_gemv_mxfp4.mojo`,
same chunk geometry, 2176-byte chunks), and `A_GATHER` makes phase 1 read
the unsorted `x` rows through `token_expert_order` instead of an
expert-sorted copy.

`HAS_GU_BIAS` adds a per-expert `[E, 2 * moe_dim]` bias to each `gate|up` row
before the activation, and `HAS_DOWN_BIAS` a per-expert `[E, hidden]` bias to
each routed expert's down result before the router-weighted sum, so the sum
carries `sum_k w_k * bias[expert_k]` as a framework-side bias add would.
Both are fp16 and laid out like the rows they join, which needs `moe_dim`
and `hidden` to be multiples of 32.
"""

from std.math import align_up, ceildiv
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import sync_hvx_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .ffn_activation import ffn_act_type, ffn_gelu_tanh
from ..gemv_mxfp6 import (
    MXFP6_GEMV_WIN_CHUNKS,
    _ACC_BYTES,
    _CHUNK_BYTES,
    _CHUNK_K,
    _HALF_LANES,
    _LANES,
    _NUM_COMPUTE_THREADS,
    _TILE_ROWS,
    _gemv_accumulate,
)
from ..grouped_matmul_ragged.grouped_gemv_mxfp4 import (
    MXFP4_GEMV_WIN_CHUNKS,
    _CHUNK_BYTES as _MX4_CHUNK_BYTES,
    _gemv_accumulate_mxfp4,
    grouped_gemv_mxfp4_kernel,
    grouped_gemv_mxfp4_vtcm_bytes,
)
from ..grouped_matmul_ragged.grouped_gemv_mxfp6 import (
    _MAX_TILES_PER_WORKER,
    _SCAN_W,
    _active_expert_lanes,
    _clear_lane,
    _first_live_lane,
    grouped_gemv_mxfp6_kernel,
    grouped_gemv_mxfp6_vtcm_bytes,
)
from ..matmul.matmul_smem_alloc import GENERIC_VTCM_SLACK, GENERIC_VTCM_TOTAL
from ..utils import DRAGONFLY_NUM_CORES, global_barrier
from qaic_max.dma import DMAOps, UINT16_MAX_U32
from ..glm53.layer_trace import ST_QE_SLOTMAP, glm53_stamp

comptime _WIN_CHUNKS: Int = MXFP6_GEMV_WIN_CHUNKS
comptime _WIN_BYTES: Int = _WIN_CHUNKS * _CHUNK_BYTES
comptime _MX4_WIN_BYTES: Int = MXFP4_GEMV_WIN_CHUNKS * _MX4_CHUNK_BYTES
comptime _VEC_W: Int = 64

# Routed-row bound (`num_tokens * TOP_K`) this arm serves; past it the launch
# takes the HMX arm. Sized for a decode batch of 8 at top-8 routing; each
# phase's VTCM scratch is reserved for this many rows.
comptime FFN_GEMV_ARM_MAX_ROWS: Int = 64
# Two vector-aligned slots per thread, each holding one 32-column bias tile.
comptime _DBIAS_BYTES: Int = 2 * HVX_VECTOR_SIZE


@inline(.always)
def _round_up(x: Int, m: Int) -> Int:
    return (x + m - 1) // m * m


@inline(.always)
def _gemv_arm_phase2_vtcm_bytes[
    mxfp4: Bool = False,
    HAS_GU_BIAS: Bool = False,
    HAS_DOWN_BIAS: Bool = False,
](hidden: Int, moe_dim: Int, num_total_experts: Int, rows: Int) -> Int:
    """Phase 2's scratch: B double buffers, the staged `gate|up` rows, the
    activation rows, accumulators, and the staged tables."""
    var leg = _round_up(moe_dim, _TILE_ROWS)
    var gu_row_bytes = align_up(2 * leg * 2, HVX_VECTOR_SIZE)
    var act_row_bytes = align_up(
        ceildiv(moe_dim, _CHUNK_K) * _CHUNK_K * 2, HVX_VECTOR_SIZE
    )
    comptime win_bytes = _MX4_WIN_BYTES if mxfp4 else _WIN_BYTES
    return (
        _NUM_COMPUTE_THREADS * 2 * win_bytes
        + rows * gu_row_bytes
        + HVX_VECTOR_SIZE
        + rows * act_row_bytes
        + _NUM_COMPUTE_THREADS * _ACC_BYTES
        + align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
        + align_up(num_total_experts * 4, HVX_VECTOR_SIZE)
        + 3 * align_up(rows * 4, HVX_VECTOR_SIZE)
        + align_up(rows * 2, HVX_VECTOR_SIZE)
        + (2 * gu_row_bytes if HAS_GU_BIAS else 0)
        + (_NUM_COMPUTE_THREADS * _DBIAS_BYTES if HAS_DOWN_BIAS else 0)
    )


@inline(.always)
def ffn_gemv_arm_applies[
    B_MXFP4: Bool = False,
    A_GATHER: Bool = False,
    HAS_GU_BIAS: Bool = False,
    HAS_DOWN_BIAS: Bool = False,
](
    num_cores: Int,
    num_total_experts: Int,
    total_tokens: Int,
    hidden: Int,
    moe_dim: Int,
) -> Bool:
    """Whether this launch takes the GEMV arm.

    Every bound is a fixed-size budget the kernel would otherwise overrun,
    checked here because the kernel's own `debug_assert`s compile out at the
    default assert level: the row scratch, the grouped phase's per-worker
    resolved-tile list, the 2D DMA descriptor's 16-bit row width, one
    weight window per down tile, the `gate|up` scratch fitting the
    `[rows, hidden]` partials buffer it borrows, and VTCM. A launch failing
    any of them takes the HMX arm, which is correct and merely slower.
    """
    if total_tokens < 1 or total_tokens > FFN_GEMV_ARM_MAX_ROWS:
        return False
    var leg = _round_up(moe_dim, _TILE_ROWS)
    if 2 * leg > hidden:
        return False
    comptime if HAS_GU_BIAS:
        if leg != moe_dim:
            return False
    comptime if HAS_DOWN_BIAS:
        if hidden % _TILE_ROWS != 0:
            return False
    var active_bound = min(num_total_experts, total_tokens)
    var gu_tiles_per_worker = ceildiv(
        active_bound * ceildiv(2 * leg, _TILE_ROWS),
        num_cores * _NUM_COMPUTE_THREADS,
    )
    if gu_tiles_per_worker > _MAX_TILES_PER_WORKER:
        return False
    if hidden * 2 > Int(UINT16_MAX_U32) or 2 * leg * 2 > Int(UINT16_MAX_U32):
        return False
    comptime assert (
        B_MXFP4 or not A_GATHER
    ), "ffn gemv arm: the gathered load is MXFP4-only"
    comptime W_CHUNKS = MXFP4_GEMV_WIN_CHUNKS if B_MXFP4 else _WIN_CHUNKS
    if ceildiv(moe_dim, _CHUNK_K) > W_CHUNKS:
        return False
    var budget = GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK
    comptime if B_MXFP4:
        if (
            grouped_gemv_mxfp4_vtcm_bytes(
                hidden, num_total_experts, FFN_GEMV_ARM_MAX_ROWS, A_GATHER
            )
            > budget
        ):
            return False
    else:
        if (
            grouped_gemv_mxfp6_vtcm_bytes(
                hidden, num_total_experts, FFN_GEMV_ARM_MAX_ROWS
            )
            > budget
        ):
            return False
    return (
        _gemv_arm_phase2_vtcm_bytes[B_MXFP4, HAS_GU_BIAS, HAS_DOWN_BIAS](
            hidden, moe_dim, num_total_experts, FFN_GEMV_ARM_MAX_ROWS
        )
        <= budget
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gemv_arm_act_row[
    gelu_scale: Float64, act: ffn_act_type = ffn_gelu_tanh
](
    act_out: Pointer[Float16, MutUnsafeAnyOrigin],
    gu: Pointer[Float16, MutUnsafeAnyOrigin],
    moe_dim: Int,
    leg: Int,
    k_padded: Int,
    first_vec: Int = 0,
    last_vec: Int = -1,
    with_tail: Bool = True,
):
    """`act_out[k] = act(gu[k], gu[leg + k], gelu_scale)` for one routed row,
    `k < moe_dim`, with `[moe_dim, k_padded)` zeroed so the grid's padded
    last chunk cannot contribute.

    `[first_vec, last_vec)` (`last_vec < 0`: every full vector) limits the
    full vectors computed, and `with_tail` the ragged vector and the zeroing,
    so threads can share a row: the parts together are the whole row.

    A ragged `moe_dim` is finished with one full-width vector shifted back
    to end exactly at `moe_dim` (it recomputes up to 63 idempotent values),
    never a scalar tail: a scalar `tanh` costs more than a whole vector. A
    `moe_dim` under one vector instead runs one vector from 0 and relies
    on the zeroing after it, so `k_padded` must then leave room for it --
    true in VTCM (a chunk is 128 wide), and the DDR caller requires
    `moe_dim >= 64`.
    """
    var scale_v = SIMD[.float16, _VEC_W](Float16(gelu_scale))
    var n_full = moe_dim // _VEC_W
    for kv in range(first_vec, n_full if last_vec < 0 else last_vec):
        var off = kv * _VEC_W
        var g = gu.unsafe_load[width=_VEC_W](off)
        var u = gu.unsafe_load[width=_VEC_W](leg + off)
        act_out.unsafe_store[width=_VEC_W](off, act[_VEC_W](g, u, scale_v))
    if not with_tail:
        return
    if n_full * _VEC_W < moe_dim:
        var off = moe_dim - _VEC_W if moe_dim >= _VEC_W else 0
        var g = gu.unsafe_load[width=_VEC_W](off)
        var u = gu.unsafe_load[width=_VEC_W](leg + off)
        act_out.unsafe_store[width=_VEC_W](off, act[_VEC_W](g, u, scale_v))
    var aligned = min(ceildiv(moe_dim, _VEC_W) * _VEC_W, k_padded)
    for k in range(moe_dim, aligned):
        act_out.unsafe_offset(k)[] = 0
    var zero_v = SIMD[.float16, _VEC_W](0)
    for off in range(aligned, k_padded, _VEC_W):
        act_out.unsafe_store[width=_VEC_W](off, zero_v)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gemv_arm_add_bias_row(
    gu: Pointer[Float16, MutUnsafeAnyOrigin],
    bias: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_cols: Int,
):
    """`gu[k] += bias[k]` for `k < gu_cols`, whole vectors only: both rows
    sit in VTCM padded to a vector, and the pad is never read as data."""
    for off in range(0, gu_cols, _VEC_W):
        gu.unsafe_store[width=_VEC_W](
            off,
            gu.unsafe_load[width=_VEC_W](off)
            + bias.unsafe_load[width=_VEC_W](off),
        )


@inline(.never)
def _gemv_arm_down_combine[
    num_cores: Int,
    TOP_K: Int,
    gelu_scale: Float64,
    act: ffn_act_type = ffn_gelu_tanh,
    mxfp4: Bool = False,
    HAS_GU_BIAS: Bool = False,
    HAS_DOWN_BIAS: Bool = False,
](
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_scratch: Pointer[Float16, MutUnsafeAnyOrigin],
    W_down: Pointer[UInt8, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    moe_dim: Int,
    total_tokens: Int,
    num_tokens: Int,
    gu_bias: Optional[Pointer[Float16, MutUnsafeAnyOrigin]] = None,
    down_bias: Optional[Pointer[Float16, MutUnsafeAnyOrigin]] = None,
):
    """Phase 2: activation, then the per-token down GEMV with the combine
    folded in. HVX threads only; see the module docstring. `mxfp4` reads
    `W_down` as the MXFP4 grid (2,176 B chunks, `_gemv_accumulate_mxfp4`) in
    place of MXFP6; the False default is the original code. `gu_bias` and
    `down_bias` are read only under their flags."""
    comptime chunk_bytes = _MX4_CHUNK_BYTES if mxfp4 else _CHUNK_BYTES
    comptime win_chunks = MXFP4_GEMV_WIN_CHUNKS if mxfp4 else _WIN_CHUNKS
    comptime win_bytes = _MX4_WIN_BYTES if mxfp4 else _WIN_BYTES
    var thread_id = Int(npu_thread_idx())
    if thread_id >= _NUM_COMPUTE_THREADS:
        # Measurement build only: the thread skips the slot map but reaches
        # its stage (`ST_QE_SLOTMAP`).
        glm53_stamp(ST_QE_SLOTMAP)
        return
    var nsp_id = Int(npu_core_idx())
    var effective_num_cores = min(Int(num_cores), Int(npu_num_cores()))

    var leg = _round_up(moe_dim, _TILE_ROWS)
    var gu_cols = 2 * leg
    var chunks_per_tile = ceildiv(moe_dim, _CHUNK_K)
    var tile_bytes = chunks_per_tile * chunk_bytes
    var k_padded = chunks_per_tile * _CHUNK_K
    var row_tiles = ceildiv(hidden, _TILE_ROWS)
    var b_expert_stride = row_tiles * tile_bytes
    debug_assert(
        chunks_per_tile <= win_chunks,
        "ffn gemv arm: a down tile must fit one weight window",
    )

    var vtcm = VTCMAllocator()
    var win_ring = vtcm.alloc(_NUM_COMPUTE_THREADS * 2 * win_bytes)
    var bufs = win_ring.unsafe_offset(thread_id * 2 * win_bytes)
    var gu_row_bytes = align_up(gu_cols * 2, HVX_VECTOR_SIZE)
    var gu_vtcm = vtcm.alloc(total_tokens * gu_row_bytes + HVX_VECTOR_SIZE)
    var act_row_bytes = align_up(k_padded * 2, HVX_VECTOR_SIZE)
    var act_vtcm = vtcm.alloc(total_tokens * act_row_bytes)
    var acc_base = vtcm.alloc(_NUM_COMPUTE_THREADS * _ACC_BYTES)
    var acc_slot = acc_base.unsafe_offset(
        thread_id * _ACC_BYTES
    ).unsafe_bitcast[Float32]()
    var esi_bytes = align_up((num_total_experts + 1) * 4, HVX_VECTOR_SIZE)
    var eid_bytes = align_up(num_total_experts * 4, HVX_VECTOR_SIZE)
    var rows_bytes = align_up(total_tokens * 4, HVX_VECTOR_SIZE)
    var w_bytes = align_up(total_tokens * 2, HVX_VECTOR_SIZE)
    var meta = vtcm.alloc(esi_bytes + eid_bytes + 3 * rows_bytes + w_bytes)
    var esi_vtcm = meta.unsafe_bitcast[UInt32]()
    var eid_vtcm = meta.unsafe_offset(esi_bytes).unsafe_bitcast[Int32]()
    var restore_vtcm = meta.unsafe_offset(esi_bytes + eid_bytes).unsafe_bitcast[
        UInt32
    ]()
    var row_wid = meta.unsafe_offset(
        esi_bytes + eid_bytes + rows_bytes
    ).unsafe_bitcast[Int32]()
    var slot_wid = meta.unsafe_offset(
        esi_bytes + eid_bytes + 2 * rows_bytes
    ).unsafe_bitcast[Int32]()
    var w_vtcm = meta.unsafe_offset(
        esi_bytes + eid_bytes + 3 * rows_bytes
    ).unsafe_bitcast[Float16]()
    var gub_vtcm = vtcm.alloc(2 * gu_row_bytes if HAS_GU_BIAS else 0)
    var dbias_ring = vtcm.alloc(
        _NUM_COMPUTE_THREADS * _DBIAS_BYTES if HAS_DOWN_BIAS else 0
    )
    var dbias = dbias_ring.unsafe_offset(thread_id * _DBIAS_BYTES)
    debug_assert(
        _gemv_arm_phase2_vtcm_bytes[mxfp4, HAS_GU_BIAS, HAS_DOWN_BIAS](
            hidden, moe_dim, num_total_experts, total_tokens
        )
        <= vtcm.size,
        "ffn gemv arm: phase-2 scratch exceeds the VTCM budget",
    )

    if thread_id == 0:
        var h_esi = DMAOps.submit_linear(
            UInt32(0),
            expert_start_indices.unsafe_bitcast[UInt8](),
            UInt32((num_total_experts + 1) * 4),
            meta,
            True,
            0,
        )
        var h_eid = DMAOps.submit_linear(
            UInt32(0),
            expert_ids.unsafe_bitcast[UInt8](),
            UInt32(num_total_experts * 4),
            meta.unsafe_offset(esi_bytes),
            True,
            0,
        )
        var h_restore = DMAOps.submit_linear(
            UInt32(0),
            restore_token_order.unsafe_bitcast[UInt8](),
            UInt32(total_tokens * 4),
            meta.unsafe_offset(esi_bytes + eid_bytes),
            True,
            0,
        )
        var h_w = DMAOps.submit_linear(
            UInt32(0),
            router_weight.unsafe_bitcast[UInt8](),
            UInt32(total_tokens * 2),
            meta.unsafe_offset(esi_bytes + eid_bytes + 3 * rows_bytes),
            True,
            0,
        )
        var h_gu = DMAOps.submit_2d_unsafe(
            UInt32(0),
            gu_scratch.unsafe_bitcast[UInt8](),
            gu_vtcm,
            UInt32(total_tokens),
            UInt32(gu_cols * 2),
            UInt32(gu_row_bytes),
            UInt32(gu_cols * 2),
            True,
            0,
        )
        _ = DMAOps.wait(h_esi)
        _ = DMAOps.wait(h_eid)
        _ = DMAOps.wait(h_restore)
        _ = DMAOps.wait(h_w)
        _ = DMAOps.wait(h_gu)

        # Expert-sorted row -> weight index, one forward pass over the
        # slots; then token-major slot -> weight index through the restore
        # map. An inactive slot's rows never exist, so its -1 is never read;
        # a negative id on a live row (expert parallelism's unowned expert,
        # router weight 0) reads expert 0's tiles and contributes 0.
        # Only active experts hold rows, so a vector scan visits just those
        # (an inactive expert's row range is empty).
        var esi_i32 = esi_vtcm.unsafe_bitcast[Int32]()
        for e0 in range(0, num_total_experts, _SCAN_W):
            var live = _active_expert_lanes(esi_i32, e0, num_total_experts)
            while live.reduce_or():
                var lane = _first_live_lane(live)
                var e = e0 + lane
                var wid = max(Int(eid_vtcm.unsafe_offset(e)[]), 0)
                for r in range(
                    Int(esi_vtcm.unsafe_offset(e)[]),
                    Int(esi_vtcm.unsafe_offset(e + 1)[]),
                ):
                    row_wid.unsafe_offset(r)[] = Int32(wid)
                live = _clear_lane(live, lane)
        for s in range(total_tokens):
            slot_wid.unsafe_offset(s)[] = row_wid.unsafe_offset(
                Int(restore_vtcm.unsafe_offset(s)[])
            )[]

        var gu_f16 = gu_vtcm.unsafe_bitcast[Float16]()
        var act_f16 = act_vtcm.unsafe_bitcast[Float16]()
        # Each routed row's expert bias streams through two VTCM slots, the
        # next row's DMA in flight while this row is added and activated.
        var bias_handle: UInt32 = 0
        comptime if HAS_GU_BIAS:
            bias_handle = DMAOps.submit_linear(
                UInt32(0),
                gu_bias.value()
                .unsafe_offset(Int(row_wid[]) * gu_cols)
                .unsafe_bitcast[UInt8](),
                UInt32(gu_cols * 2),
                gub_vtcm,
                True,
                0,
            )
        for r in range(total_tokens):
            comptime if HAS_GU_BIAS:
                var next_bias_handle: UInt32 = 0
                if r + 1 < total_tokens:
                    next_bias_handle = DMAOps.submit_linear(
                        UInt32(0),
                        gu_bias.value()
                        .unsafe_offset(
                            Int(row_wid.unsafe_offset(r + 1)[]) * gu_cols
                        )
                        .unsafe_bitcast[UInt8](),
                        UInt32(gu_cols * 2),
                        gub_vtcm.unsafe_offset(((r + 1) & 1) * gu_row_bytes),
                        True,
                        0,
                    )
                _ = DMAOps.wait(bias_handle)
                bias_handle = next_bias_handle
                _gemv_arm_add_bias_row(
                    gu_f16.unsafe_offset(r * (gu_row_bytes // 2)),
                    gub_vtcm.unsafe_offset(
                        (r & 1) * gu_row_bytes
                    ).unsafe_bitcast[Float16](),
                    gu_cols,
                )
            _gemv_arm_act_row[gelu_scale, act](
                act_f16.unsafe_offset(r * (act_row_bytes // 2)),
                gu_f16.unsafe_offset(r * (gu_row_bytes // 2)),
                moe_dim,
                leg,
                k_padded,
            )
    sync_hvx_threads(UInt32(thread_id))
    # Measurement build only: the qwen4_exp MoE half stamps the end of the
    # slot-map stage here (`ST_QE_SLOTMAP`, `glm53/layer_trace.mojo`), past
    # the rendezvous so every thread records it.
    glm53_stamp(ST_QE_SLOTMAP)
    var act_pairs = act_vtcm.unsafe_bitcast[Int32]()
    var act_row_pairs = act_row_bytes // 4

    # NSPs before threads, as the grouped GEMV deals its tiles: the weight
    # stream is a per-NSP resource.
    var num_units = num_tokens * row_tiles
    var first_unit = nsp_id + effective_num_cores * thread_id
    var unit_stride = effective_num_cores * _NUM_COMPUTE_THREADS
    if first_unit >= num_units:
        return
    var my_units = ceildiv(num_units - first_unit, unit_stride)
    var total_steps = my_units * TOP_K

    @__allow_legacy_any_origin_fields
    def tile_addr(
        step: Int,
    ) {
        imm W_down,
        imm first_unit,
        imm unit_stride,
        imm row_tiles,
        imm slot_wid,
        imm b_expert_stride,
        imm tile_bytes,
    } -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        var unit = first_unit + (step // TOP_K) * unit_stride
        var tok = unit // row_tiles
        var tile = unit - tok * row_tiles
        var wid = Int(slot_wid.unsafe_offset(tok * TOP_K + (step % TOP_K))[])
        return W_down.unsafe_offset(wid * b_expert_stride + tile * tile_bytes)

    # The down bias row slice for a step's (token, expert, tile): one 32-column
    # fp16 tile, so it follows the weight tile's own indexing.
    var dbias_src = C
    comptime if HAS_DOWN_BIAS:
        dbias_src = down_bias.value()

    @__allow_legacy_any_origin_fields
    def bias_addr(
        step: Int,
    ) {
        imm dbias_src,
        imm first_unit,
        imm unit_stride,
        imm row_tiles,
        imm slot_wid,
        imm hidden,
    } -> Pointer[UInt8, MutUnsafeAnyOrigin]:
        var unit = first_unit + (step // TOP_K) * unit_stride
        var tok = unit // row_tiles
        var tile = unit - tok * row_tiles
        var wid = Int(slot_wid.unsafe_offset(tok * TOP_K + (step % TOP_K))[])
        return dbias_src.unsafe_offset(
            wid * hidden + tile * _TILE_ROWS
        ).unsafe_bitcast[UInt8]()

    var handle = DMAOps.submit_linear(
        UInt32(thread_id), tile_addr(0), UInt32(tile_bytes), bufs, True, 0
    )
    var dbias_handle: UInt32 = 0
    comptime if HAS_DOWN_BIAS:
        dbias_handle = DMAOps.submit_linear(
            UInt32(thread_id),
            bias_addr(0),
            UInt32(_TILE_ROWS * 2),
            dbias,
            True,
            0,
        )
    var out_acc = SIMD[.float32, _HALF_LANES](0)
    for step in range(total_steps):
        var unit = first_unit + (step // TOP_K) * unit_stride
        var k = step % TOP_K
        var tok = unit // row_tiles
        var tile = unit - tok * row_tiles
        var cur = bufs.unsafe_offset((step & 1) * win_bytes)

        var next_handle: UInt32 = 0
        if step + 1 < total_steps:
            next_handle = DMAOps.submit_linear(
                UInt32(thread_id),
                tile_addr(step + 1),
                UInt32(tile_bytes),
                bufs.unsafe_offset((1 - (step & 1)) * win_bytes),
                True,
                0,
            )
        var next_dbias_handle: UInt32 = 0
        comptime if HAS_DOWN_BIAS:
            if step + 1 < total_steps:
                next_dbias_handle = DMAOps.submit_linear(
                    UInt32(thread_id),
                    bias_addr(step + 1),
                    UInt32(_TILE_ROWS * 2),
                    dbias.unsafe_offset((1 - (step & 1)) * HVX_VECTOR_SIZE),
                    True,
                    0,
                )
        _ = DMAOps.wait(handle)
        handle = next_handle
        comptime if HAS_DOWN_BIAS:
            _ = DMAOps.wait(dbias_handle)
            dbias_handle = next_dbias_handle

        if k == 0:
            out_acc = SIMD[.float32, _HALF_LANES](0)
        acc_slot.unsafe_store[width=_LANES](0, SIMD[.float32, _LANES](0))
        var row = Int(restore_vtcm.unsafe_offset(tok * TOP_K + k)[])
        comptime if mxfp4:
            _gemv_accumulate_mxfp4(
                acc_slot,
                cur,
                act_pairs.unsafe_offset(row * act_row_pairs),
                chunks_per_tile,
            )
        else:
            _gemv_accumulate(
                acc_slot,
                cur,
                act_pairs.unsafe_offset(row * act_row_pairs),
                chunks_per_tile,
            )
        # Lane `r` is (row r, even K) and lane `32 + r` is (row r, odd K),
        # so one add folds the accumulator -- `gemv_mxfp6_impl`'s tail.
        var halves = acc_slot.unsafe_load[width=_LANES](0).split()
        var rows = rebind[SIMD[.float32, _HALF_LANES]](halves[0]) + rebind[
            SIMD[.float32, _HALF_LANES]
        ](halves[1])
        # The HMX arm's partials are fp16 in DDR; round the same way before
        # the fp32 weighted sum (`_ffn_combine_token_rm`'s arithmetic).
        var partial16 = rows.cast[.float16]()
        comptime if HAS_DOWN_BIAS:
            partial16 = partial16 + dbias.unsafe_offset(
                (step & 1) * HVX_VECTOR_SIZE
            ).unsafe_bitcast[Float16]().unsafe_load[width=_HALF_LANES](0)
        var partial = partial16.cast[.float32]()
        var w = Float32(w_vtcm.unsafe_offset(tok * TOP_K + k)[])
        out_acc = out_acc + SIMD[.float32, _HALF_LANES](w) * partial

        if k == TOP_K - 1:
            var col0 = tile * _TILE_ROWS
            var c_row = C.unsafe_offset(tok * hidden + col0)
            if col0 + _TILE_ROWS <= hidden:
                c_row.unsafe_store[width=_HALF_LANES](
                    0, out_acc.cast[.float16]()
                )
            else:
                for r in range(hidden - col0):
                    c_row.unsafe_offset(r)[] = out_acc[r].cast[.float16]()


@inline(.never)
def ffn_gemv_combine_kernel[
    num_cores: Int,
    TOP_K: Int,
    gelu_scale: Float64,
    act: ffn_act_type = ffn_gelu_tanh,
    B_MXFP4: Bool = False,
    A_GATHER: Bool = False,
    HAS_GU_BIAS: Bool = False,
    HAS_DOWN_BIAS: Bool = False,
](
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    W_gate_up: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_down: Pointer[UInt8, MutUnsafeAnyOrigin],
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_scratch: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    moe_dim: Int,
    total_tokens: Int,
    num_tokens: Int,
    gu_bias: Pointer[Float16, MutUnsafeAnyOrigin],
    down_bias: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """Device entry point; see the module docstring for the two phases.

    `A` is the expert-sorted `[total_tokens, hidden]`, `W_gate_up`/`W_down`
    the per-expert packed grids (`FFNMegaMoEMxfp6Op`'s layout), `C` the
    combined `[num_tokens, hidden]`, `gu_scratch` a DDR `[total_tokens,
    2 * round32(moe_dim)]` the phases hand the `gate|up` rows through. Under
    `A_GATHER`, `A` is instead the unsorted `[num_tokens, hidden]` and
    `token_expert_order` maps each sorted row to its source slot. `gu_bias`
    and `down_bias` must be real buffers but are read only under their flags.

    `@inline(.never)` is load-bearing on each phase: fusing an HVX body
    into the enqueued closure hangs the dragonfly JIT.
    """
    var leg = _round_up(moe_dim, _TILE_ROWS)
    comptime if B_MXFP4:
        grouped_gemv_mxfp4_kernel[
            num_cores,
            rows_max=FFN_GEMV_ARM_MAX_ROWS,
            gather_top_k=TOP_K if A_GATHER else 0,
        ](
            gu_scratch,
            A,
            W_gate_up,
            expert_start_indices,
            expert_ids,
            num_total_experts,
            total_tokens,
            hidden,
            2 * leg,
            token_expert_order,
        )
    else:
        grouped_gemv_mxfp6_kernel[num_cores, rows_max=FFN_GEMV_ARM_MAX_ROWS](
            gu_scratch,
            A,
            W_gate_up,
            expert_start_indices,
            expert_ids,
            num_total_experts,
            total_tokens,
            hidden,
            2 * leg,
        )
    # Every core's `gate|up` rows must be in DDR before any core stages
    # them; every launched thread joins, the idle fifth thread included.
    global_barrier[num_cores]()
    _gemv_arm_down_combine[
        num_cores, TOP_K, gelu_scale, act, B_MXFP4, HAS_GU_BIAS, HAS_DOWN_BIAS
    ](
        C,
        gu_scratch,
        W_down,
        expert_start_indices,
        expert_ids,
        restore_token_order,
        router_weight,
        num_total_experts,
        hidden,
        moe_dim,
        total_tokens,
        num_tokens,
        gu_bias,
        down_bias,
    )


def ffn_gemv_combine_dispatch[
    TOP_K: Int,
    loss_scale_recip: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    act: ffn_act_type = ffn_gelu_tanh,
    B_MXFP4: Bool = False,
    A_GATHER: Bool = False,
    HAS_GU_BIAS: Bool = False,
    HAS_DOWN_BIAS: Bool = False,
](
    ctx: DeviceContext,
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    W_gate_up: Pointer[UInt8, MutUnsafeAnyOrigin],
    W_down: Pointer[UInt8, MutUnsafeAnyOrigin],
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    gu_scratch: Pointer[Float16, MutUnsafeAnyOrigin],
    expert_start_indices: Pointer[UInt32, MutUnsafeAnyOrigin],
    expert_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    restore_token_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    hidden: Int,
    moe_dim: Int,
    num_tokens: Int,
    token_expert_order: Optional[Pointer[UInt32, MutUnsafeAnyOrigin]] = None,
    gu_bias: Optional[Pointer[Float16, MutUnsafeAnyOrigin]] = None,
    down_bias: Optional[Pointer[Float16, MutUnsafeAnyOrigin]] = None,
) raises:
    """Compiles and enqueues `ffn_gemv_combine_kernel`. The caller must have
    checked `ffn_gemv_arm_applies`. `gu_scratch` needs `num_tokens * TOP_K
    * 2 * round32(moe_dim)` fp16 elements; the op lends it its partials
    output, which `ffn_gemv_arm_applies` has checked is wide enough.

    `token_expert_order` is required under `A_GATHER`, `gu_bias` under
    `HAS_GU_BIAS` (`[E, 2 * moe_dim]`) and `down_bias` under `HAS_DOWN_BIAS`
    (`[E, hidden]`). Otherwise the kernel never reads them, but the JIT still
    needs a real buffer behind every pointer argument, so a tensor the launch
    already owns stands in."""
    if num_tokens < 1:
        raise Error("ffn_gemv_combine_dispatch: num_tokens must be positive")
    comptime if HAS_GU_BIAS:
        if not gu_bias:
            raise Error("ffn_gemv_combine_dispatch: HAS_GU_BIAS needs gu_bias")
    comptime if HAS_DOWN_BIAS:
        if not down_bias:
            raise Error(
                "ffn_gemv_combine_dispatch: HAS_DOWN_BIAS needs down_bias"
            )
    comptime if A_GATHER:
        if not token_expert_order:
            raise Error(
                "ffn_gemv_combine_dispatch: A_GATHER needs token_expert_order"
            )
    comptime gelu_scale = 1.0 / Float64(loss_scale_recip)
    comptime npu_fn = ffn_gemv_combine_kernel[
        num_cores=num_cores,
        TOP_K=TOP_K,
        gelu_scale=gelu_scale,
        act=act,
        B_MXFP4=B_MXFP4,
        A_GATHER=A_GATHER,
        HAS_GU_BIAS=HAS_GU_BIAS,
        HAS_DOWN_BIAS=HAS_DOWN_BIAS,
    ]
    var compiled = ctx.compile_function[npu_fn]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        A,
        W_gate_up,
        W_down,
        C,
        gu_scratch,
        expert_start_indices,
        expert_ids,
        restore_token_order,
        router_weight,
        token_expert_order.value() if token_expert_order else restore_token_order,
        num_total_experts,
        hidden,
        moe_dim,
        num_tokens * TOP_K,
        num_tokens,
        gu_bias.value() if gu_bias else router_weight,
        down_bias.value() if down_bias else router_weight,
    )
