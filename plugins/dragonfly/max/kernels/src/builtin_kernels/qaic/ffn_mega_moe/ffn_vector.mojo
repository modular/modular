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
"""Vector bodies specific to the dragonfly fused MoE FFN kernel.

Every function here that touches an HVX register is `@inline(.never)`. That is
load-bearing, not hygiene: a function boundary prevents the reordering that
deadlocks on HVX unit reservation, and an inlined fused chain hangs the dragonfly
JIT (see the rationale in `matmul_prefill_2d.mojo`'s module docstring). Every
body is sharded by contiguous re-chunking over `NUM_LANES` (`ceildiv(n,
NUM_LANES)`), never by a fixed shard id, so it is correct at any lane count.
The A croutonize, the fold, the decroutonize and the K-tail zero-fill are
reused from `matmul_prefill_2d.mojo` unchanged.
"""

from std.math import ceildiv, iota
from std.memory import bitcast
from std.os import abort
from std.sys import masked_store, size_of
from std.sys.intrinsics import llvm_intrinsic
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    hmx_thread_id,
    num_hvx_threads,
    thread_mask,
)
from .ffn_io import FFN_DMA_TID

from .ffn_activation import ffn_act_type, ffn_gelu_tanh
from .ffn_vtcm import ffn_chunk_bytes

# the whole-tile decroutonize + single store (Step A/B)
# is chunked into CHUNK_ROWS-row pieces so a chunk's store overlaps the NEXT
# chunk's decroutonize instead of waiting for the whole tile to unpack first.
# A multiple of 32 (HMX_M) so every chunk's crouton extent stays HMX-tile
# aligned (mc_curr is always a 32-multiple, so mc_curr - i*CHUNK_ROWS is too).
comptime FFN_CHUNK_ROWS: Int = 256
comptime FFN_HMX_TID: Int = hmx_thread_id()
comptime FFN_NUM_LANES: Int = num_hvx_threads()

# on the 4-lane part the HMX thread (tid4) IS lane 3 on the ai100,
# and is inside the blocking HMX call for the duration
# of H(k, s) — only the other `FFN_NUM_LANES - 1` lanes are free to fold
# strip s-1 concurrently. A 8-lane part has HMX on its own
# dedicated thread, distinct from all 8 vector lanes, so every lane stays
# free during H and the fold uses the full lane count. `is_hmx` (not this
# constant) is still what call sites branch on — this is arithmetic derived
# from the same `FFN_NUM_LANES` shape, not a second source of truth.
comptime FFN_FOLD_LANES: Int = (
    FFN_NUM_LANES - 1 if FFN_NUM_LANES == 4 else FFN_NUM_LANES
)

# The strip barrier's real participants: every vector lane plus the HMX
# thread, DMA excluded (DMA has nothing to do inside the strip loop — see
# the module docstring's rev G pseudocode). `thread_mask()` is "every thread
# of the core"; clearing `FFN_DMA_TID`'s bit leaves exactly that set on
# both the 4-lane part (tid0 excluded from {0..4}) and a 8-lane
# part (tid9 excluded from {0..9}).
comptime FFN_STRIP_MASK: UInt32 = UInt32(thread_mask()) & ~(
    UInt32(1) << UInt32(FFN_DMA_TID)
)

# The "convert team" barrier's real participants — every thread EXCEPT the
# HMX thread (DMA/tid0 joins here, unlike `FFN_STRIP_MASK` which excludes
# DMA and keeps HMX). The HMX thread is busy issuing H(k)'s strips throughout
# this window and never waits on the convert team inside a k-tile (its only wait
# is the next k-tile's B2) — see the module docstring's rev G step A2 pseudocode.
comptime FFN_CONVERT_MASK: UInt32 = UInt32(thread_mask()) & ~(
    UInt32(1) << UInt32(FFN_HMX_TID)
)

# Crouton geometry: 32 spatials x 32 channels fp16 = 2 KiB = 16 vectors of 64
# halfwords, row pairs halfword-interleaved.
comptime _VEC_W: Int = 64
comptime _VEC_ALIGN: Int = 128


@inline(.always)
def _vshuffvdd(
    vu: SIMD[.int32, 32], vv: SIMD[.int32, 32], rt: Int32
) -> SIMD[.int32, 64]:
    """`vshuff(Vu,Vv,Rt)`: element-interleave two vectors into a pair (lo =
    `slice[32, 0]`, hi = `slice[32, 32]`); `Rt` is the element granularity."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vshuffvdd.128B",
        SIMD[.int32, 64],
        has_side_effect=False,
    ](vu, vv, rt)


@inline(.always)
def _vror(vu: SIMD[.int32, 32], rt: Int32) -> SIMD[.int32, 32]:
    """`vror(Vu, Rt)`: rotate the 128-byte vector so byte `Rt` lands in lane
    0."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vror.128B",
        SIMD[.int32, 32],
        has_side_effect=False,
    ](vu, rt)


@inline(.never)
def _ffn_activation_gu_crouton[
    dtype: DType,
    NUM_LANES: Int,
    loss_scale_recip: Int,
    act: ffn_act_type = ffn_gelu_tanh,
    GATE_UP_BIAS: Bool = False,
    BIAS_INTERLEAVED: Bool = False,
](
    ggu: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst: Pointer[UInt8, MutUnsafeAnyOrigin],
    mc_curr: Int,
    gu: Int,
    real_w: Int,
    out_w: Int,
    out_stride: Int,
    lane: UInt32,
    gu_bias: Optional[Pointer[Scalar[dtype], MutUnsafeAnyOrigin]] = None,
    col0: Int = 0,
    moe_dim: Int = 0,
):
    """Crouton-to-crouton `act(gate, up, scale)` for one column
    slice of the activation output.

    `ggu` is one pass's `mc_curr x gu` combined tile, gate in the low
    `gu / 2` columns and up in the high ones. `dst` is the slice's origin
    inside a wider `out_stride`-column crouton, so successive passes fill
    disjoint column ranges of the same tile. Columns `[real_w, out_w)` carry
    no gate/up data and are zeroed, which is how the `[round32(moe_dim),
    NCg)` pad gets cleared on the final pass.

    A crouton block's internal (spatial, channel) permutation is identical
    between gate, up and output, so each 2048-byte block is 16 flat 64-wide
    vector lanes with no unshuffle. Sharded by contiguous row block.

    With `GATE_UP_BIAS`, `gu_bias` is the expert's `[2 * moe_dim]` gate/up
    bias (`[gate | up]`, or pairs with `BIAS_INTERLEAVED`) and `col0` the
    slice's first column; each column's bias is added to gate and up before
    `act`. Columns at or past `moe_dim` get no bias, so their output stays
    zero.
    """
    comptime assert dtype == .float16, "`act` is an fp16 function"
    comptime CR_BLOCK_W: Int = 1024
    comptime VEC_W: Int = 64
    var leg_blocks = (gu // 2) // 32
    var gu_blocks = gu // 32
    var real_blocks = real_w // 32
    var out_blocks = out_w // 32
    var stride_blocks = out_stride // 32
    var n_yb = mc_curr // 32
    var per_lane = ceildiv(n_yb, NUM_LANES)
    var yb_start = Int(lane) * per_lane
    var yb_end = min(yb_start + per_lane, n_yb)
    var ggu_ptr = ggu.unsafe_bitcast[Scalar[dtype]]()
    var out_ptr = dst.unsafe_bitcast[Scalar[dtype]]()
    var scale_v = SIMD[dtype, VEC_W](
        Scalar[dtype](1.0 / Float64(loss_scale_recip))
    )
    var zero_v = SIMD[dtype, VEC_W](0)
    comptime if GATE_UP_BIAS:
        comptime assert (
            loss_scale_recip == 1
        ), "a gate/up bias needs unscaled gate and up"
        guard case .some(bias) = gu_bias else:
            abort()
        # A vector holds two rows of 32 columns, halfword-interleaved, so
        # element `i` is column `i // 2`. One bias vector per column block
        # serves every row block.
        for kb in range(real_blocks):
            var gate_b = zero_v
            var up_b = zero_v
            for i in range(32):
                var col = col0 + kb * 32 + i
                if col < moe_dim:
                    var g: Scalar[dtype]
                    var u: Scalar[dtype]
                    comptime if BIAS_INTERLEAVED:
                        g = bias.unsafe_offset(2 * col)[]
                        u = bias.unsafe_offset(2 * col + 1)[]
                    else:
                        g = bias.unsafe_offset(col)[]
                        u = bias.unsafe_offset(moe_dim + col)[]
                    gate_b[2 * i] = g
                    gate_b[2 * i + 1] = g
                    up_b[2 * i] = u
                    up_b[2 * i + 1] = u
            for yb in range(yb_start, yb_end):
                var gate_base = yb * gu_blocks * CR_BLOCK_W + kb * CR_BLOCK_W
                var up_base = gate_base + leg_blocks * CR_BLOCK_W
                var out_base = yb * stride_blocks * CR_BLOCK_W + kb * CR_BLOCK_W
                for v in range(0, CR_BLOCK_W, VEC_W):
                    var gv = (
                        ggu_ptr.unsafe_offset(gate_base)
                        .unsafe_offset(v)
                        .unsafe_load[width=VEC_W, alignment=128]()
                    )
                    var uv = (
                        ggu_ptr.unsafe_offset(up_base)
                        .unsafe_offset(v)
                        .unsafe_load[width=VEC_W, alignment=128]()
                    )
                    (
                        out_ptr.unsafe_offset(out_base).unsafe_offset(v)
                    ).unsafe_store[alignment=128](
                        act[VEC_W](
                            (gv + gate_b).cast[.float16](),
                            (uv + up_b).cast[.float16](),
                            scale_v.cast[.float16](),
                        ).cast[dtype]()
                    )
        for yb in range(yb_start, yb_end):
            var dst_row = yb * stride_blocks * CR_BLOCK_W
            for kb in range(real_blocks, out_blocks):
                var out_base = dst_row + kb * CR_BLOCK_W
                for v in range(0, CR_BLOCK_W, VEC_W):
                    out_ptr.unsafe_offset(out_base).unsafe_offset(
                        v
                    ).unsafe_store[alignment=128](zero_v)
        return
    for yb in range(yb_start, yb_end):
        var src_row = yb * gu_blocks * CR_BLOCK_W
        var dst_row = yb * stride_blocks * CR_BLOCK_W
        for kb in range(real_blocks):
            var gate_base = src_row + kb * CR_BLOCK_W
            var up_base = src_row + (leg_blocks + kb) * CR_BLOCK_W
            var out_base = dst_row + kb * CR_BLOCK_W
            for v in range(0, CR_BLOCK_W, VEC_W):
                var gv = (
                    ggu_ptr.unsafe_offset(gate_base)
                    .unsafe_offset(v)
                    .unsafe_load[width=VEC_W, alignment=128]()
                )
                var uv = (
                    ggu_ptr.unsafe_offset(up_base)
                    .unsafe_offset(v)
                    .unsafe_load[width=VEC_W, alignment=128]()
                )
                (out_ptr.unsafe_offset(out_base).unsafe_offset(v)).unsafe_store[
                    alignment=128
                ](
                    act[VEC_W](
                        gv.cast[.float16](),
                        uv.cast[.float16](),
                        scale_v.cast[.float16](),
                    ).cast[dtype]()
                )
        for kb in range(real_blocks, out_blocks):
            var out_base = dst_row + kb * CR_BLOCK_W
            for v in range(0, CR_BLOCK_W, VEC_W):
                out_ptr.unsafe_offset(out_base).unsafe_offset(v).unsafe_store[
                    alignment=128
                ](zero_v)


@inline(.always)
def _ffn_zero_fill_run[
    dtype: DType,
    NUM_LANES: Int,
](ptr: MutPointer[Scalar[dtype], _], count: Int, lane: UInt32):
    """Zeros `count` contiguous elements at `ptr`, `NUM_LANES`-way.

    The run's 128-byte-aligned body is zeroed with whole HVX vector stores,
    strided over the lanes; the head up to the first aligned address and the
    tail after the last whole vector (fewer than one vector each) are
    element-strided scalar stores. No store touches a byte outside the run.
    """
    comptime VEC_ELEMS: Int = _VEC_ALIGN // size_of[dtype]()
    var head = (
        VEC_ELEMS - (Int(ptr) // size_of[dtype]()) % VEC_ELEMS
    ) % VEC_ELEMS
    if head > count:
        head = count
    var body_vecs = (count - head) // VEC_ELEMS
    var tail_start = head + body_vecs * VEC_ELEMS
    var zero = SIMD[dtype, VEC_ELEMS](0)
    for i in range(Int(lane), head, NUM_LANES):
        ptr.unsafe_offset(i)[] = Scalar[dtype](0)
    for v in range(Int(lane), body_vecs, NUM_LANES):
        ptr.unsafe_offset(head + v * VEC_ELEMS).unsafe_store[
            alignment=_VEC_ALIGN
        ](zero)
    for i in range(tail_start + Int(lane), count, NUM_LANES):
        ptr.unsafe_offset(i)[] = Scalar[dtype](0)


@inline(.never)
def _ffn_zero_fill_gu_gap[
    dtype: DType,
    NUM_LANES: Int,
](
    bgu_raw: MutPointer[UInt8, _],
    kc: Int,
    moe_dim: Int,
    leg: Int,
    lane: UInt32,
):
    """Zeros the two N-axis row gaps of the per-leg-padded combined gate+up
    raw tile -- `[moe_dim, leg)` (gate's own pad) and `[leg + moe_dim,
    2 * leg)` (up's), `leg = round32(moe_dim)`. Unlike the K-tail zero-fill
    (a COLUMN range across every row), these rows
    are never written by either leg's DMA at all (`_ffn_issue_stage1` DMAs
    only the real `[0, moe_dim)`/`[leg, leg + moe_dim)` rows of the raw
    tile from `W_gate_up`'s `[0, moe_dim)`/`[moe_dim, 2 * moe_dim)` rows),
    so the whole row (every K column) is garbage and must be zeroed, not
    just a K-pad slice -- otherwise a NaN left over from a previous unit's
    tile would survive gelu-mul (`0 * NaN == NaN`) into the activation's pad
    columns.
    Each gap is a flat contiguous run of `(leg - moe_dim) * kc` elements
    (`Bgu_raw` is row-major with row stride `kc`), zeroed `NUM_LANES`-way
    by `_ffn_zero_fill_run`: 90,112 elements per call at Gemma4 TP4's
    `leg - moe_dim == 16`, `kc == 2816`, which as scalar stores take a large
    share of an fp16 unit.
    Called unconditionally every k-tile (the gap's position does not
    depend on `k`), before conversion, same barrier point as the K-tail
    zero-fill.
    """
    var ptr = bgu_raw.unsafe_bitcast[Scalar[dtype]]()
    var total = (leg - moe_dim) * kc
    _ffn_zero_fill_run[dtype, NUM_LANES](
        ptr.unsafe_offset(moe_dim * kc), total, lane
    )
    _ffn_zero_fill_run[dtype, NUM_LANES](
        ptr.unsafe_offset((leg + moe_dim) * kc), total, lane
    )


@inline(.never)
def _ffn_zero_fill_bd_pad[
    dtype: DType,
    NUM_LANES: Int,
](
    bd_raw: MutPointer[UInt8, _],
    nc_curr: Int,
    ncg: Int,
    moe_dim: Int,
    lane: UInt32,
):
    """Zeros Bd's raw `(nc_curr, ncg)` row-major down-weight tile's
    `[moe_dim, ncg)` K-pad columns, `NUM_LANES`-way row-strided.

    The shared `_prefill_zero_fill_b` (matmul_prefill_2d.mojo) only
    vectorizes a pad wide enough to contain one full 32-element chunk and
    falls back to a fully scalar, one-element-at-a-time store loop
    otherwise -- exactly Gemma4 TP4's own case, where `ncg - moe_dim ==
    16` never reaches 32, so every row paid 16 scalar stores. On the device
    that scalar path costs the same per stage-3 tile at any `MC` -- `NCg`
    and `moe_dim` are both `MC`-independent, which is why the cost looked
    like a fixed per-unit floor rather than one that scaled with the
    shape. This decomposes the same pad into a binary cascade of vector
    stores (32, 16, 8, 4, 2, 1 elements) instead of one fixed 32-wide-
    or-nothing split, so a 16-wide pad (or any width up to 63, `NCg -
    moe_dim`'s own ceiling since `NCg = round_up(moe_dim, 64)`) needs at
    most a handful of vector stores and never a per-element one.

    Kept FFN-local rather than editing `_prefill_zero_fill_rows` itself:
    that function is shared with the dense prefill kernel, which this
    project's own standing guard (HANDOFF.md 10) requires stay untouched
    absent an `objdump`-equivalence proof.
    """
    var ptr = bd_raw.unsafe_bitcast[Scalar[dtype]]()
    var pad = ncg - moe_dim
    if pad <= 0:
        return
    for r in range(Int(lane), nc_curr, NUM_LANES):
        var base = r * ncg + moe_dim
        var off = 0
        var remaining = pad
        if remaining >= 32:
            ptr.unsafe_offset(base).unsafe_offset(off).unsafe_store[width=32](
                SIMD[dtype, 32](0)
            )
            off += 32
            remaining -= 32
        if remaining >= 16:
            ptr.unsafe_offset(base).unsafe_offset(off).unsafe_store[width=16](
                SIMD[dtype, 16](0)
            )
            off += 16
            remaining -= 16
        if remaining >= 8:
            ptr.unsafe_offset(base).unsafe_offset(off).unsafe_store[width=8](
                SIMD[dtype, 8](0)
            )
            off += 8
            remaining -= 8
        if remaining >= 4:
            ptr.unsafe_offset(base).unsafe_offset(off).unsafe_store[width=4](
                SIMD[dtype, 4](0)
            )
            off += 4
            remaining -= 4
        if remaining >= 2:
            ptr.unsafe_offset(base).unsafe_offset(off).unsafe_store[width=2](
                SIMD[dtype, 2](0)
            )
            off += 2
            remaining -= 2
        if remaining >= 1:
            ptr.unsafe_offset(base + off)[] = Scalar[dtype](0)


@inline(.never)
def _ffn_zero_fill_mxfp6_ktail[
    NUM_LANES: Int,
    B_MXFP4: Bool = False,
    B_MXFP8: Bool = False,
](
    bgu_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    ncgu: Int,
    kc1: Int,
    kc_valid: Int,
    lane: UInt32,
):
    """`B_MXFP6` counterpart of the fp16 B K-tail fill: zero the trailing chunks
    `_dma_b`'s real-K clamp did not fetch, so they decode to `0.0` (an all-zero
    MX chunk does at any scale). `kc_valid` is always 128-aligned here."""
    comptime CHUNK_K: Int = 128
    comptime CHUNK_BYTES = ffn_chunk_bytes[B_MXFP4, B_MXFP8]
    var chunks_nominal = ceildiv(kc1, CHUNK_K)
    var chunks_real = ceildiv(kc_valid, CHUNK_K)
    if chunks_real >= chunks_nominal:
        return
    var tile_stride = chunks_nominal * CHUNK_BYTES
    var pad_start = chunks_real * CHUNK_BYTES
    var pad_bytes = tile_stride - pad_start
    var num_row_tiles = ncgu // 32
    for rt in range(Int(lane), num_row_tiles, NUM_LANES):
        var base = rt * tile_stride + pad_start
        for off in range(pad_bytes):
            bgu_raw.unsafe_offset(base + off)[] = UInt8(0)


@inline(.never)
def _ffn_convert_b[
    NUM_LANES: Int,
](
    B_cr: MutPointer[UInt8, _],
    B_raw: ImmPointer[UInt8, _],
    n_rows: Int,
    k_cols: Int,
    lane: UInt32,
):
    """fp16 row-major `[n_rows, k_cols]` weight tile (contraction along the
    columns) -> HMX RHS crouton, in-house.

    `n_rows`/`k_cols` are runtime `Int`s: the unrolled HVX butterfly
    transpose below depends only on `NUM_LANES`, never on the tile shape.

    Port of the attention path's `_cm_f16_to_crouton`, whose output is
    byte-identical to `hmx_cm_matmul_rhs_to_crouton_16b` with weight
    dims `{x=K_COLS, y=N_ROWS}` (`test_fa_f16_crouton_bytecmp`), generalized
    from that kernel's fixed `BN` row count to `N_ROWS`. The lanes split each
    32-row group evenly (`32 // NUM_LANES` rows each), run the transpose
    butterfly, then write disjoint lane windows of the same 128 B output
    vectors through `masked_store`, so there is no read-modify-write and no
    cross-lane dependency, at 4 lanes and at 8.
    """
    debug_assert(k_cols % 64 == 0, "aligned fp16 load needs k_cols % 64 == 0")
    debug_assert(n_rows % 32 == 0, "n_rows must be a multiple of 32")
    comptime assert NUM_LANES == 4 or NUM_LANES == 8
    comptime rows = 32 // NUM_LANES
    var K_STRIDE = k_cols * 32  # crouton elements per 32-row group
    var k_cr = B_cr.unsafe_bitcast[Float16]()
    var k_rm = B_raw.unsafe_bitcast[Float16]()
    var tid = Int(lane)
    var n = tid * rows

    comptime window_width = rows * 2
    var lane_idx = iota[.int32, _VEC_W]()
    var window = lane_idx.ge(
        SIMD[.int32, _VEC_W](window_width * tid)
    ) & lane_idx.lt(SIMD[.int32, _VEC_W](window_width * (tid + 1)))

    for n32 in range(0, n_rows, 32):
        var out_n = (n32 // 32) * K_STRIDE
        for k32 in range(0, k_cols, 64):
            var n_vals = Array[SIMD[.int32, 32], rows](uninitialized=True)
            comptime for ni in range(rows):
                n_vals[ni] = bitcast[.int32, 32](
                    k_rm.unsafe_load[width=_VEC_W, alignment=HVX_VECTOR_SIZE](
                        (n32 + n + ni) * k_cols + k32
                    )
                )

            comptime num_transpose_passes = 3 if rows == 8 else 2
            comptime for pshift in range(1, num_transpose_passes + 1):
                comptime p = 1 << pshift
                comptime for bi in range(0, rows, p):
                    comptime for bj in range(p // 2):
                        var res = _vshuffvdd(
                            n_vals[bi + bj + p // 2],
                            n_vals[bi + bj],
                            Int32(p * 2),
                        )
                        n_vals[bi + bj] = res.slice[32, offset=0]()
                        n_vals[bi + bj + p // 2] = res.slice[32, offset=32]()

            comptime for k in range(0, 64, rows * 2):
                var store_idx = out_n + (k32 * 32 + k * 32)
                comptime for ki in range(rows):
                    var rotated = _vror(n_vals[ki], Int32((k - n * 2) * 2))
                    masked_store[size=_VEC_W, alignment=_VEC_ALIGN](
                        value=bitcast[.float16, _VEC_W](rotated),
                        addr=k_cr.unsafe_offset(store_idx).unsafe_offset(
                            ki * _VEC_W
                        ),
                        mask=window,
                    )


# Combine (phase B of the fused `moe.combine`): the tile's partials are
# one row-major matrix `[n * TOP_K, hidden]` whose row `t * TOP_K + k` is
# token `t`'s `k`-th partial (spec 7.5.7, option B': phase A decroutonizes,
# the DMA gather into the tile slot applies the permute, so phase B never
# sees a crouton). A token's `TOP_K` rows are consecutive, its weighted sum
# is a sum over consecutive rows at the same column, and the fp32
# accumulator of a column block IS the row-major output segment, so the sum
# stores row-major directly.
#
# Bit-exactness against `moe_combine.mojo` is the contract: per output
# element the same fp32 ops in the same order -- `acc = 0; for k ascending:
# acc = acc + w[k] * x[k]` with `w` the fp16 weight widened and `x` the fp16
# partial widened, then one cast to the output dtype. Vector width and lane
# position never enter the result. The reference finishes `hidden % 64` tail
# columns in scalar fp32; so does this body, but scalar contraction may round
# differently in the last place, which the test holds to one ulp there.
#
# A term whose router weight is exactly 0 is skipped, not added as `0 * x`.
# Under expert parallelism the partial rows of experts this device does not
# own are never written and carry a zero weight, and `0 * NaN` would poison
# the sum. For finite partials skipping is bit-exact, which
# `run_skip_zero_ab_case` in `test_ffn_mega_moe.mojo` checks on device
# against the unguarded loop, and tokens with no zero weight run that loop.
comptime _COMBINE_ACC: DType = DType.float32


@inline(.always)
def _ffn_combine_rows_rm[
    dtype: DType,
    TOP_K: Int,
    out_dtype: DType,
    ALIGN: Int,
](
    pb_ptr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    w_ptr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out_ptr: Pointer[Scalar[out_dtype], MutUnsafeAnyOrigin],
    t_start: Int,
    t_end: Int,
    hidden: Int,
):
    """Tokens `[t_start, t_end)` of one tile, 64 columns (one HVX vector of
    fp16) at a time, then the `hidden % 64` tail columns in scalar fp32.
    `ALIGN` is the row alignment of both buffers: 128 when the row stride
    `hidden * 2` is a multiple of 128 bytes, else 2 (unaligned HVX access)."""
    var n_vec = hidden // _VEC_W
    var col_tail = n_vec * _VEC_W
    for t in range(t_start, t_end):
        var weights = Array[Scalar[_COMBINE_ACC], TOP_K](uninitialized=True)
        var all_live = True
        comptime for k in range(TOP_K):
            weights[k] = w_ptr.unsafe_offset(t * TOP_K + k)[].cast[
                _COMBINE_ACC
            ]()
            all_live = all_live & (weights[k] != 0)
        var src = pb_ptr.unsafe_offset(t * TOP_K * hidden)
        var row = out_ptr.unsafe_offset(t * hidden)
        if all_live:
            _ffn_combine_token_rm[dtype, TOP_K, out_dtype, ALIGN, False](
                src, weights, row, n_vec, col_tail, hidden
            )
        else:
            _ffn_combine_token_rm[dtype, TOP_K, out_dtype, ALIGN, True](
                src, weights, row, n_vec, col_tail, hidden
            )


@inline(.always)
def _ffn_combine_token_rm[
    dtype: DType,
    TOP_K: Int,
    out_dtype: DType,
    ALIGN: Int,
    SKIP_ZERO: Bool,
](
    src: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    weights: Array[Scalar[_COMBINE_ACC], TOP_K],
    row: Pointer[Scalar[out_dtype], MutUnsafeAnyOrigin],
    n_vec: Int,
    col_tail: Int,
    hidden: Int,
):
    """One token's weighted sum. `SKIP_ZERO` leaves out every `k` whose
    weight is exactly 0 without reading its partial row; `False` is the
    all-live fast path."""
    for j in range(n_vec):
        var acc = SIMD[_COMBINE_ACC, _VEC_W](0)
        comptime for k in range(TOP_K):
            comptime if SKIP_ZERO:
                if weights[k] == 0:
                    continue
            var x = (
                src.unsafe_offset(k * hidden)
                .unsafe_offset(j * _VEC_W)
                .unsafe_load[width=_VEC_W, alignment=ALIGN]()
            )
            acc = (
                acc
                + SIMD[_COMBINE_ACC, _VEC_W](weights[k])
                * x.cast[_COMBINE_ACC]()
            )
        (row.unsafe_offset(j * _VEC_W)).unsafe_store[alignment=ALIGN](
            acc.cast[out_dtype]()
        )
    for c in range(col_tail, hidden):
        var acc = Scalar[_COMBINE_ACC](0)
        comptime for k in range(TOP_K):
            comptime if SKIP_ZERO:
                if weights[k] == 0:
                    continue
            acc = (
                acc
                + weights[k]
                * src.unsafe_offset(k * hidden + c)[].cast[_COMBINE_ACC]()
            )
        row.unsafe_offset(c)[] = acc.cast[out_dtype]()


@inline(.never)
def _ffn_combine_rm[
    dtype: DType,
    TOP_K: Int,
    out_dtype: DType,
    PB_LANES: Int,
](
    pb: Pointer[UInt8, MutUnsafeAnyOrigin],
    router_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    n: Int,
    hidden: Int,
    lane: UInt32,
):
    """`out[t, :] = sum_k router_w[t, k] * partial[t, k, :]` for the `n`
    tokens of one tile, fp32 accumulation, `out_dtype` store.

    `pb` is the tile's partials, row-major `[n * TOP_K, hidden]` with row
    `t * TOP_K + k` token `t`'s `k`-th partial. `router_w` is `[n, TOP_K]`
    and is read straight from DDR, as `moe_combine.mojo` reads it. `out_rm`
    is row-major `[n, hidden]`. Sharded by contiguous re-chunking of the
    token rows over `PB_LANES`.
    """
    comptime assert TOP_K >= 1, "_ffn_combine_rm: TOP_K must be >= 1"
    var per_lane = ceildiv(n, PB_LANES)
    var t_start = Int(lane) * per_lane
    var t_end = min(t_start + per_lane, n)
    var pb_ptr = pb.unsafe_bitcast[Scalar[dtype]]()
    var out_ptr = out_rm.unsafe_bitcast[Scalar[out_dtype]]()
    if (hidden * size_of[dtype]()) % _VEC_ALIGN == 0:
        _ffn_combine_rows_rm[dtype, TOP_K, out_dtype, _VEC_ALIGN](
            pb_ptr, router_w, out_ptr, t_start, t_end, hidden
        )
    else:
        _ffn_combine_rows_rm[dtype, TOP_K, out_dtype, 2](
            pb_ptr, router_w, out_ptr, t_start, t_end, hidden
        )


@inline(.always)
def _ffn_combine_rows_rm_sliced[
    dtype: DType,
    TOP_K: Int,
    out_dtype: DType,
    ALIGN: Int,
](
    pb_ptr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    w_ptr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out_ptr: Pointer[Scalar[out_dtype], MutUnsafeAnyOrigin],
    t_start: Int,
    t_end: Int,
    hidden: Int,
    slices: Int,
):
    """`_ffn_combine_rows_rm` with each token's `slices * TOP_K` rows and a
    zero weight always skipped. Every loop is a runtime one so the split
    path adds little code to the kernel."""
    var n_vec = hidden // _VEC_W
    var col_tail = n_vec * _VEC_W
    for t in range(t_start, t_end):
        var weights = Array[Scalar[_COMBINE_ACC], TOP_K](uninitialized=True)
        comptime for k in range(TOP_K):
            weights[k] = w_ptr.unsafe_offset(t * TOP_K + k)[].cast[
                _COMBINE_ACC
            ]()
        var src = pb_ptr.unsafe_offset(t * slices * TOP_K * hidden)
        var row = out_ptr.unsafe_offset(t * hidden)
        for j in range(n_vec):
            var acc = SIMD[_COMBINE_ACC, _VEC_W](0)
            for s in range(slices):
                for k in range(TOP_K):
                    var w = weights[k]
                    if w == 0:
                        continue
                    var x = (
                        src.unsafe_offset((s * TOP_K + k) * hidden)
                        .unsafe_offset(j * _VEC_W)
                        .unsafe_load[width=_VEC_W, alignment=ALIGN]()
                    )
                    acc = (
                        acc
                        + SIMD[_COMBINE_ACC, _VEC_W](w) * x.cast[_COMBINE_ACC]()
                    )
            (row.unsafe_offset(j * _VEC_W)).unsafe_store[alignment=ALIGN](
                acc.cast[out_dtype]()
            )
        for c in range(col_tail, hidden):
            var acc = Scalar[_COMBINE_ACC](0)
            for s in range(slices):
                for k in range(TOP_K):
                    var w = weights[k]
                    if w == 0:
                        continue
                    acc = (
                        acc
                        + w
                        * src.unsafe_offset(
                            (s * TOP_K + k) * hidden + c
                        )[].cast[_COMBINE_ACC]()
                    )
            row.unsafe_offset(c)[] = acc.cast[out_dtype]()


@inline(.never)
def _ffn_combine_rm_sliced[
    dtype: DType,
    TOP_K: Int,
    out_dtype: DType,
    PB_LANES: Int,
](
    pb: Pointer[UInt8, MutUnsafeAnyOrigin],
    router_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    n: Int,
    hidden: Int,
    lane: UInt32,
    slices: Int,
):
    """`_ffn_combine_rm` over partials split into `slices` planes: `pb` is
    row-major `[n * slices * TOP_K, hidden]`, row `(t * slices + s) * TOP_K
    + k` plane `s` of token `t`'s `k`-th partial. A function of its own so
    the unsplit path's code is the one it always was."""
    var per_lane = ceildiv(n, PB_LANES)
    var t_start = Int(lane) * per_lane
    var t_end = min(t_start + per_lane, n)
    var pb_ptr = pb.unsafe_bitcast[Scalar[dtype]]()
    var out_ptr = out_rm.unsafe_bitcast[Scalar[out_dtype]]()
    if (hidden * size_of[dtype]()) % _VEC_ALIGN == 0:
        _ffn_combine_rows_rm_sliced[dtype, TOP_K, out_dtype, _VEC_ALIGN](
            pb_ptr, router_w, out_ptr, t_start, t_end, hidden, slices
        )
    else:
        _ffn_combine_rows_rm_sliced[dtype, TOP_K, out_dtype, 2](
            pb_ptr, router_w, out_ptr, t_start, t_end, hidden, slices
        )


@inline(.always)
def _ffn_crouton_a_hvx_body[
    dtype: DType,
    ROW_ALIGN: Int,
    NUM_LANES: Int,
](
    A_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    A_crouton: Pointer[UInt8, MutUnsafeAnyOrigin],
    mc_curr: Int,
    kc: Int,
    lane: UInt32,
):
    """Pure Mojo implementation for lhs crouton conversion (row-major)."""
    comptime W: Int = 64  # 64 fp16 = 128 B = one crouton vector
    comptime CR_ALIGN: Int = 128

    var n_yb = mc_curr // 32
    var n_kb = kc // 32
    var n_j = ceildiv(n_kb, 2)
    var cr_run = n_kb * 1024  # elements per row-block's crouton run

    var per_lane = ceildiv(n_yb, NUM_LANES)
    var yb_start = Int(lane) * per_lane
    var yb_end = yb_start + per_lane
    if yb_end > n_yb:
        yb_end = n_yb

    var raw_ptr = A_raw.unsafe_bitcast[Scalar[dtype]]()
    var cr_ptr = A_crouton.unsafe_bitcast[Scalar[dtype]]()

    for yb in range(yb_start, yb_end):
        var row0 = yb * 32 * kc
        var cr_block = yb * cr_run
        for j in range(n_j):
            var col = j * W
            var cr0 = cr_block + (2 * j) * 1024
            var has_odd = 2 * j + 1 < n_kb
            var cr1 = cr_block + (2 * j + 1) * 1024
            for rp in range(16):
                var r = 2 * rp
                var lo = (
                    raw_ptr.unsafe_offset(row0)
                    .unsafe_offset(r * kc)
                    .unsafe_offset(col)
                    .unsafe_load[width=W, alignment=ROW_ALIGN]()
                )
                var hi = (
                    raw_ptr.unsafe_offset(row0)
                    .unsafe_offset((r + 1) * kc)
                    .unsafe_offset(col)
                    .unsafe_load[width=W, alignment=ROW_ALIGN]()
                )
                var halves = lo.interleave(hi).split()
                (cr_ptr.unsafe_offset(cr0).unsafe_offset(rp * W)).unsafe_store[
                    alignment=CR_ALIGN
                ](halves[0])
                if has_odd:
                    cr_ptr.unsafe_offset(cr1).unsafe_offset(
                        rp * W
                    ).unsafe_store[alignment=CR_ALIGN](halves[1])


@inline(.never)
def _ffn_crouton_a_hvx[
    dtype: DType,
    NUM_LANES: Int = num_hvx_threads(),
](
    A_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    A_crouton: Pointer[UInt8, MutUnsafeAnyOrigin],
    mc_curr: Int,
    kc: Int,
    lane: UInt32,
):
    """Converts the row-major A (LHS) tile to croutons, as
    `hmx_rm_matmul_lhs_to_crouton_16b` does, on the HVX lanes."""
    # A_raw is 128-byte aligned (HMX_INPUT_ALIGNMENT); a row load is then
    # 128-byte aligned too iff the row stride (kc*2 bytes) is itself a
    # 128-byte multiple, i.e. kc % 64 == 0. Crouton stores are ALWAYS
    # 128-byte aligned: A_crouton is 2 KiB aligned and every store offset
    # is a multiple of 128 (2048 and 128 both are) — unaffected by this
    # branch, handled identically in both specializations of the body.
    if kc % 64 == 0:
        _ffn_crouton_a_hvx_body[dtype, 128, NUM_LANES](
            A_raw, A_crouton, mc_curr, kc, lane
        )
    else:
        _ffn_crouton_a_hvx_body[dtype, 2, NUM_LANES](
            A_raw, A_crouton, mc_curr, kc, lane
        )


@inline(.never)
def _ffn_crouton_to_rm_hvx[
    dtype: DType,
    has_epilogue: Bool,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
    NUM_LANES: Int = num_hvx_threads(),
](
    acc_chunk: Pointer[UInt8, MutUnsafeAnyOrigin],
    dst_rm_chunk: Pointer[UInt8, MutUnsafeAnyOrigin],
    rows_cr: Int,
    nc_curr: Int,
    lane: UInt32,
    epilogue: EpiType,
    rows_real: Int,
    nc_real: Int,
    row_g0: Int,
    col_g0: Int,
):
    """Converts the crouton accumulator chunk to row-major on the HVX lanes,
    applying `epilogue` when `has_epilogue` is set."""
    var n_yb = rows_cr // 32
    var n_nb = nc_curr // 32
    var n_j = ceildiv(n_nb, 2)
    var cr_run = n_nb * 1024

    var per_lane = ceildiv(n_yb, NUM_LANES)
    var yb_start = Int(lane) * per_lane
    var yb_end = yb_start + per_lane
    if yb_end > n_yb:
        yb_end = n_yb

    var acc_ptr = acc_chunk.unsafe_bitcast[Scalar[dtype]]()
    var dst_ptr = dst_rm_chunk.unsafe_bitcast[Scalar[dtype]]()

    if nc_curr % 64 == 0:
        _ffn_crouton_to_rm_body[dtype, 128, has_epilogue, EpiType](
            acc_ptr,
            dst_ptr,
            yb_start,
            yb_end,
            n_j,
            n_nb,
            cr_run,
            nc_curr,
            epilogue,
            rows_real,
            nc_real,
            row_g0,
            col_g0,
        )
        return
    _ffn_crouton_to_rm_body[dtype, 2, has_epilogue, EpiType](
        acc_ptr,
        dst_ptr,
        yb_start,
        yb_end,
        n_j,
        n_nb,
        cr_run,
        nc_curr,
        epilogue,
        rows_real,
        nc_real,
        row_g0,
        col_g0,
    )


@inline(.always)
def _ffn_crouton_to_rm_body[
    dtype: DType,
    STORE_ALIGN: Int,
    has_epilogue: Bool,
    EpiType: RegisterPassable
    & ImplicitlyCopyable
    & def[w: SIMDLength, ot: DType](Int, Int, SIMD[ot, w]) -> SIMD[ot, w],
](
    acc_ptr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    dst_ptr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    yb_start: Int,
    yb_end: Int,
    n_j: Int,
    n_nb: Int,
    cr_run: Int,
    nc_curr: Int,
    epilogue: EpiType,
    rows_real: Int,
    nc_real: Int,
    row_g0: Int,
    col_g0: Int,
):
    """Shared unpack body for `_ffn_crouton_to_rm_hvx`, instantiated once
    per row-store alignment (128 when this chunk's `nc_curr` is 128-byte-row
    safe, 2 -- the element alignment -- otherwise) so the alignment argument
    to `.store()` stays a compile-time literal at each call site while the
    caller still picks between the two at runtime.

    `has_epilogue` fuses the epilogue closure into this unpack: each
    unpacked `(row_ev, row_od)` pair is passed through
    `epilogue[w, dtype](row_g, col_g, val)` (global indices, `row_g0`/
    `col_g0` being this chunk/tile's base) before its store, ONLY for a row
    `< rows_real` and a vector whose first column (`col`, local) is
    `< nc_real` — padded rows/cols are never stored by the caller either
    way (`_ffn_issue_store_deferred` only DMAs `rows_real` x `nc_real`),
    so skipping them here changes no output and avoids reading fused
    epilogue inputs (e.g. a bias tensor) past the real extent. The half-
    vector tail block (`has_odd=False`) applies the 32-wide epilogue to the
    low 32 lanes only — the upper 32 lanes are the zero-fill placeholder for
    the nonexistent `2j+1` crouton, never real data. Compiles away entirely
    when `has_epilogue=False` (byte-identical to before this parameter
    existed).
    """
    comptime W: Int = 64
    comptime CR_ALIGN: Int = 128
    for yb in range(yb_start, yb_end):
        var cr_block = yb * cr_run
        var row0 = yb * 32 * nc_curr
        for j in range(n_j):
            var col = j * W
            var cr0 = cr_block + (2 * j) * 1024
            var has_odd = 2 * j + 1 < n_nb
            var cr1 = cr_block + (2 * j + 1) * 1024
            for v in range(16):
                var c0 = (
                    acc_ptr.unsafe_offset(cr0)
                    .unsafe_offset(v * W)
                    .unsafe_load[width=W, alignment=CR_ALIGN]()
                )
                var c1 = SIMD[dtype, W](0)
                if has_odd:
                    c1 = (
                        acc_ptr.unsafe_offset(cr1)
                        .unsafe_offset(v * W)
                        .unsafe_load[width=W, alignment=CR_ALIGN]()
                    )
                # join+deinterleave is the inverse of step A's
                # interleave+split: `c0.join(c1)` is a free register-pair
                # naming (no shuffle), and `deinterleave()` reproduces
                # `vdeal(#-2)` -- even lanes = row `2v`, odd lanes = row
                # `2v+1` (same `online_softmax.mojo:877` idiom).
                var row_ev, row_od = c0.join(c1).deinterleave()
                # `row0` already includes `yb * 32 * nc_curr` — the local
                # (within-chunk) row index is `row0`'s yb-term PLUS `2*v`
                # (or `+1`), so the address offset stays `row0 + (2*v)*
                # nc_curr` (unchanged from before has_epilogue existed);
                # `local_row_ev`/`local_row_od` (for the epilogue's row_g /
                # rows_real check only) recover that same within-chunk row
                # index WITHOUT re-adding it into the address.
                var local_row_ev = yb * 32 + 2 * v
                var local_row_od = local_row_ev + 1
                var dst_ev = (
                    dst_ptr.unsafe_offset(row0)
                    .unsafe_offset((2 * v) * nc_curr)
                    .unsafe_offset(col)
                )
                var dst_od = (
                    dst_ptr.unsafe_offset(row0)
                    .unsafe_offset((2 * v + 1) * nc_curr)
                    .unsafe_offset(col)
                )
                if has_odd:
                    comptime if has_epilogue:
                        if col < nc_real:
                            if local_row_ev < rows_real:
                                row_ev = epilogue[W, dtype](
                                    row_g0 + local_row_ev,
                                    col_g0 + col,
                                    row_ev,
                                )
                            if local_row_od < rows_real:
                                row_od = epilogue[W, dtype](
                                    row_g0 + local_row_od,
                                    col_g0 + col,
                                    row_od,
                                )
                    dst_ev.unsafe_store[alignment=STORE_ALIGN](row_ev)
                    dst_od.unsafe_store[alignment=STORE_ALIGN](row_od)
                else:
                    # Odd `nc_curr/32`: crouton `2j+1` doesn't exist (`c1`
                    # is the zero-fill above), so only the low 32 columns
                    # (crouton `2j`'s real channels) are valid -- a full
                    # 64-wide store here would spill 32 garbage columns
                    # into the NEXT row (row-major wraparound), unlike step
                    # A's symmetric load-side overrun, which is a read and
                    # therefore harmless.
                    var lo_ev = row_ev.slice[32]()
                    var lo_od = row_od.slice[32]()
                    comptime if has_epilogue:
                        if col < nc_real:
                            if local_row_ev < rows_real:
                                lo_ev = epilogue[32, dtype](
                                    row_g0 + local_row_ev,
                                    col_g0 + col,
                                    lo_ev,
                                )
                            if local_row_od < rows_real:
                                lo_od = epilogue[32, dtype](
                                    row_g0 + local_row_od,
                                    col_g0 + col,
                                    lo_od,
                                )
                    dst_ev.unsafe_store[alignment=STORE_ALIGN](lo_ev)
                    dst_od.unsafe_store[alignment=STORE_ALIGN](lo_od)


@inline(.never)
def _ffn_fold_range[
    NUM_FOLD_LANES: Int,
](
    acc: Pointer[UInt8, MutUnsafeAnyOrigin],
    pad: Pointer[UInt8, MutUnsafeAnyOrigin],
    range_elems: Int,
    lane: UInt32,
):
    """Folds one HMX strip's landing pad into the ffn accumulator
    (fp16 add) over a caller-chosen contiguous row range.

    `acc`/`pad` are already offset to the strip's byte range
    (`row0 * nc_curr * 2`) by the caller. `range_elems` (= strip_rows *
    nc_curr) is always a multiple of 64: a strip's row count is a 32-multiple
    (`MC % (32 * HMX_STRIPS) == 0`, or the tile's real `mc_curr` clamp, itself
    a 32-multiple) and `nc_curr` is a 32-multiple, so their product is a
    multiple of 1024.
    """
    comptime SIMD_W: Int = 64
    # The default load/store alignment is the 2-byte element alignment, which
    # makes the HVX backend emit unaligned `vmemu` for every access (4 packets
    # per vector, and `vmemu` cannot share a packet with another vector memory
    # op). Both buffers are 2 KiB arena carve-outs and every strip offset is a
    # 128-byte multiple, so declaring the vector alignment gives aligned
    # `vmem` at 2 packets per vector; the compiler software-pipelines the loop
    # by itself, so it is deliberately not unrolled by hand.
    comptime VEC_ALIGN: Int = 128
    debug_assert(
        Int(acc) % VEC_ALIGN == 0 and Int(pad) % VEC_ALIGN == 0,
        "_ffn_fold_range: acc/pad must be 128-byte aligned",
    )
    var acc_ptr = acc.unsafe_bitcast[Float16]()
    var pad_ptr = pad.unsafe_bitcast[Float16]()
    var total_chunks = range_elems // SIMD_W
    for chunk in range(Int(lane), total_chunks, NUM_FOLD_LANES):
        var off = chunk * SIMD_W
        (acc_ptr.unsafe_offset(off)).unsafe_store[alignment=VEC_ALIGN](
            acc_ptr.unsafe_offset(off).unsafe_load[
                width=SIMD_W, alignment=VEC_ALIGN
            ]()
            + pad_ptr.unsafe_offset(off).unsafe_load[
                width=SIMD_W, alignment=VEC_ALIGN
            ]()
        )


@inline(.never)
def _ffn_zero_fill_a[
    dtype: DType,
    NUM_LANES: Int = FFN_NUM_LANES,
](
    A_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    mc_rows: Int,
    kc: Int,
    kc_valid: Int,
    lane: UInt32,
):
    """Zeros `A_raw`'s `[kc_valid, kc)` K-pad lanes so the HMX dot product's
    K-pad contribution is exactly 0 (K is the reduction dim, unlike M/N whose
    pad rows/cols are simply discarded at the store). Mirrors
    `run_matmul_generic_batch`'s A-pad zero-fill
    (`matmul_universal_impl.mojo`). `NUM_LANES`-way lane-strided: under A1,
    `lane` = `thread_id - 1` (one of 0-3, `NUM_LANES` defaults to `FFN_NUM_LANES`
    == 4) and each of tid 1-4 zeroes rows `lane, lane+4, ...`. Runs
    concurrently with tid 0's in-flight DMA wait (see the module docstring's
    merged-B1 note) — the zeroed bytes are disjoint from the DMA's real K
    range. Called only under a `thread_id >= 1` guard, never from tid 0 —
    tid 0 cannot execute an HVX/vector instruction on this target (a plain
    `pop.global_alloc`/VTCM atomic works fine from tid 0; a vector store
    does not — confirmed on-device: this exact call from tid 0 hangs the
    device, and a no-op replacement at the same call site does not). Rev G
    step A2's `CONVERT_OVERLAP` branch passes `NUM_LANES=FFN_FOLD_LANES`
    (3) and `lane = thread_id - 1` restricted to tid 1-3, since its
    "convert team" (tid 0-3) otherwise includes tid 0.
    """
    _ffn_zero_fill_rows[dtype, NUM_LANES](A_raw, mc_rows, kc, kc_valid, lane)


@inline(.always)
def _ffn_zero_fill_rows[
    dtype: DType,
    NUM_LANES: Int = FFN_NUM_LANES,
](
    raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    rows: Int,
    kc: Int,
    kc_valid: Int,
    lane: UInt32,
):
    """Zeros exactly `[kc_valid, kc)` of every `lane`-strided row of a
    row-major (rows, kc) tile. `kc` is always an HMX-tile (32) multiple
    (`KC % 32 == 0`, asserted elsewhere), but `kc_valid` (`K_real - k*KC`)
    is NOT — this kernel takes an arbitrary `K_real`, and only the
    production menu happens to admit K_pad sets that keep every k-tile's
    `kc_valid` 32-aligned (confirmed: a direct-dispatch test with
    `K % 32 != 0` and a ragged last k-tile reproduced wrong output on
    device before this fix — a misaligned `alignment=64` 32-wide store
    both starts before `kc_valid` (re-zeroing already-valid K columns is
    harmless) and, more importantly, OVERRUNS past `kc` into the next
    row's leading columns, corrupting real data there).

    Splits at `aligned_start = ceil32(kc_valid)`: a scalar head over
    `[kc_valid, aligned_start)` (at most 31 elements, never crosses a row
    boundary since `aligned_start <= kc`), then whole 32-wide
    `alignment=64` vector stores over `[aligned_start, kc)` — `row_base`
    (`r * kc`, `kc` a 32-multiple) and `aligned_start` are both 32-element
    multiples, so every vector store's byte offset is a genuine 64-byte
    multiple, not just an assumed one."""
    comptime PAD_W: Int = 32
    comptime PAD_ALIGN: Int = 64
    var ptr = raw.unsafe_bitcast[Scalar[dtype]]()
    var zero = SIMD[dtype, PAD_W](0)
    var aligned_start = ((kc_valid + PAD_W - 1) // PAD_W) * PAD_W
    if aligned_start > kc:
        aligned_start = kc
    for r in range(Int(lane), rows, NUM_LANES):
        var row_base = r * kc
        for c in range(kc_valid, aligned_start):
            ptr.unsafe_offset(row_base + c)[] = Scalar[dtype](0)
        for c in range(aligned_start, kc, PAD_W):
            ptr.unsafe_offset(row_base).unsafe_offset(c).unsafe_store[
                alignment=PAD_ALIGN
            ](zero)


@inline(.never)
def _ffn_zero_fill_b[
    dtype: DType,
    NUM_LANES: Int = FFN_NUM_LANES,
](
    B_raw: Pointer[UInt8, MutUnsafeAnyOrigin],
    nc_curr: Int,
    kc: Int,
    kc_valid: Int,
    lane: UInt32,
):
    """Zeros `B_raw`'s `[kc_valid, kc)` K-pad lanes (b_transposed row-major
    (nc_curr, kc) tile, row stride kc) — same layout, `NUM_LANES`-way lane-
    strided parallelization, and reason as `_ffn_zero_fill_a`.

    `_croutonize_b_tile_generic` (`matmul_universal_impl.mojo`) can ALSO do
    this internally, but its internal zero-fill block ends with an
    unconditional `sync_threads` — a full 5-thread barrier — reached only by
    whichever threads call it. This kernel calls `_croutonize_b_tile_generic`
    from tid 1-4 only (tid 0 is DMA-only, per the module docstring), so that
    internal barrier would be a 4-thread rendezvous tid 0 never joins: a
    deadlock (confirmed on-device: hangs whenever `kc_valid < KC`, passes
    whenever `kc_valid == KC`). Doing the zero-fill here instead, at the same
    merged-B1 barrier point A's zero-fill uses, and then calling
    `_croutonize_b_tile_generic` with `kc_valid` forced to `kc` (never true
    K-tail), keeps its internal `if kc_valid < kc:` branch — and the barrier
    inside it — from firing at all.
    """
    _ffn_zero_fill_rows[dtype, NUM_LANES](B_raw, nc_curr, kc, kc_valid, lane)
