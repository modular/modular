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
"""Quantised-KV paged FlashAttention DECODE kernel (q_len=1 per batch).

Byte-wide-KV twin of `fa_decode_hvx_ragged_paged`: K and V are bytes in DDR
(int8 under five scale schemes, or fp8 E4M3UZ), while Q, the softmax and the
output stay fp16 and the byte->f16 upcast is fused into the QK / PV fmac loops.

Every pipeline stage is the SAME helper the half-precision kernel runs, imported
from `fa_decode_hvx_ragged_paged`; only the byte->f16 convert path, the dequant
scale ring and the entry point live here, so the two cache layouts cannot drift
apart in the helpers.
"""
from qaic_max.hmx import HMX_ALIGNMENT
from qaic_max.qshim import (
    qshim_multicast_xfer,
    qshim_sync_nsps,
    qshim_udma_wait,
    qshim_wait_on_multicast,
)
from qaic_max.vtcm import VTCMAllocator
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
)
from std.bit import log2_floor
from std.math import ceildiv, iota as std_iota, min
from std.memory import bitcast
from std.sys import size_of
from std.sys.intrinsics import llvm_intrinsic

from ..utils import read_cycle_counter
from qaic_max.dma import DMAOps
from ..tile.batch_crouton import BATCH_CROUTON_ROWS

from ._mha_per_tile import (
    fa_paged_table_fits,
    PagedTileMeta,
    SPARSE_MAX_QUERY_ROWS,
    _FA_PAGED_MAX_BATCH,
    _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    _kv_dma_src,
    _kv_tile_start,
    _sparse_ids_in_sequence,
    _launch_fatal,
    _sparse_live_block_count,
    _sparse_meta_stride,
    _sparse_submit_row_lists,
)
from qaic_max.sync import sync_threads

from .fa_decode_hvx_ragged_paged import (
    BN_DEC_PAGED,
    FA_DECODE_LOAD_THREAD_ID,
    FA_DECODE_NUM_HVX,
    MAX_PROFILED_TILES,
    P_STAGES_DEC_PAGED,
    TS_SLOTS_PER_CORE,
    _DEC_MC_SYNCPOINTS,
    _DEC_SLICE_MIN_TILES_MULT,
    _dec_accum_chunk,
    _dec_correction,
    _dec_epilogue,
    _dec_init_state,
    _dec_load,
    _dec_merge_to_partial,
    _dec_meta_dma,
    _dec_mma_pv,
    _dec_mma_qk,
    _dec_partial_weights,
    _dec_prefetch_next,
    _dec_prologue_dma,
    _dec_crouton_q,
    _dec_softmax,
    _dec_store_reduced,
)


# ===----------------------------------------------------------------------=== #
# Quantised-KV decode. K and V are bytes in DDR; Q, the softmax and the output
# stay fp16, and the byte->f16 upcast is fused into the QK / PV fmac loops, so
# no f16 K/V tile is ever materialized. Everything from here down is private to
# `fa_decode_hvx_ragged_paged_fp8`.
# ===----------------------------------------------------------------------=== #


# ===----------------------------------------------------------------------=== #
# fp8 (E4M3UZ) -> f16 upcast via a 256-entry byte->hword VLUT on the HVX
# PERMUTE/SHIFT unit (`vlut16`), NOT the MULTIPLY unit.  Replaces the prior
# bit-manip `×256` renormalize (one `vmpy.hf.hf` per chunk that contended with
# the QK/PV `vmpy.sf.hf.acc` fmac).  The table bakes sign / denormal / NaN /
# dequant-scale host-side, so the convert is ZERO arithmetic ops.
#
# vlut16 semantics (V68 HVX PRM p.235-237, `Vxx.h |= vlut16(Vu.b,Vv.h,Rt)`):
#   matchval = Rt & 0xF  -> 4-bit high-nibble match => 16 passes (Rt=0..15)
#     cover all 256 codes (NOT 8 -- that is `vlut32`'s 3-bit byte-LUT count).
#   Each pass looks up `Vv.w[idx % 32].h[(Rt>>1)&1]` for matching bytes, and the
#   output is DE-INTERLEAVED (even input bytes -> result vector 0, odd -> vec 1),
#   so a `vshuffvdd(p1,p0,-2)` re-interleaves to natural order.  Table layout +
#   reinterleave verified bit-exact for all 256 E4M3UZ codes.
# ===----------------------------------------------------------------------=== #


# 4 packed table vectors x 64 hwords.  16 vlut passes cover 256 codes, but
# passes {4V..4V+3} address DISJOINT (word,half) slots of table vector V, so
# only 4 distinct vectors are needed (pass p reads vector p>>2).  Hoisting 4
# vectors (vs reloading 16/chunk) keeps register pressure low (no VTCM spill)
# and removes the per-chunk table-load -> vlut dependency chain.
comptime DEQ_TABLE_HWORDS: Int = 256


@inline(.always)
def _vlut16or(
    acc: SIMD[.int32, 64],
    idx: SIMD[.int32, 32],
    tbl: SIMD[.int32, 32],
    p: Int32,
) -> SIMD[.int32, 64]:
    """One OR-accumulate `vlut16` pass (`V6_vlutvwh_oracc`): matches bytes whose
    high nibble == `p`, looks up the baked hword, ORs into `acc` (a hword pair).
    """
    return llvm_intrinsic[
        "llvm.hexagon.V6.vlutvwh.oracc.128B",
        SIMD[.int32, 64],
        has_side_effect=False,
    ](acc, idx, tbl, p)


@inline(.always)
def _vshuffvdd(
    vu: SIMD[.int32, 32], vv: SIMD[.int32, 32], rt: Int32
) -> SIMD[.int32, 64]:
    """`vshuff(Vu,Vv,Rt)` (`V6_vshuffvdd`): hword interleave of the vlut output
    pair back to natural byte order (Rt=-2 => 2-byte element granularity)."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vshuffvdd.128B",
        SIMD[.int32, 64],
        has_side_effect=False,
    ](vu, vv, rt)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _e4m3uz_to_f16_vlut(
    out_f16: Pointer[Float16, MutUnsafeAnyOrigin],
    in_fp8: Pointer[UInt8, MutUnsafeAnyOrigin],
    tbl: Pointer[Float16, MutUnsafeAnyOrigin],
    n_bytes: Int,
):
    """E4M3UZ fp8 -> f16, natural order, via 16 `vlut16or` passes + one
    `vshuffvdd`, all on the permute/shift unit.  `n_bytes` a multiple of 128.

    `hexagon_hvx` (like `_dec_qk_packed`): keeps the convert's register/VTCM
    footprint out of the per-tile loop frame that folds into the kernel.  Only
    4 packed table vectors are hoisted (comptime-indexed, ~11 vectors live
    total) -- well clear of a spill into the manually-bumped VTCM region (that
    class of spill hangs the fused decode kernel).
    """
    var tv = Array[SIMD[.int32, 32], 4](uninitialized=True)
    comptime for v in range(4):
        tv[v] = bitcast[.int32, 32](tbl.unsafe_load[width=64](v * 64))
    var i = 0
    while i < n_bytes:
        var idx = bitcast[.int32, 32](in_fp8.unsafe_load[width=128](i))
        var acc = SIMD[.int32, 64](0)
        comptime for p in range(16):
            acc = _vlut16or(acc, idx, tv[p >> 2], Int32(p))
        var p0 = acc.slice[32, offset=0]()
        var p1 = acc.slice[32, offset=32]()
        var nat = _vshuffvdd(p1, p0, Int32(-2))
        out_f16.unsafe_store[width=128](i, bitcast[.float16, 128](nat))
        i += 128


# ===----------------------------------------------------------------------=== #
# int8-KV NATIVE widen (A/B baseline for the format lever).  int8 HAS a native
# HVX byte->hword widen (unlike e4m3, which has none => the 16-op vlut): sign-
# extend byte->hword (`vunpackb`, natural order) then int16->fp16 (`vcvt.hf.h`).
# ~3 ops / 128 bytes vs the vlut's ~17.  The per-block dequant scale is folded
# into the softmax scale (K) and the output scale (V), so the widen is pure
# convert (no per-element multiply).  Verified bit-exact float(int8) for all 256
# codes; `vunpackb` preserves order (the 1-op `vcvt.hf.b` de-interleaves, so it
# is NOT used).  Runs on the HVX VX/shift unit (same lane family as the fmac's
# inputs) — the lever here is the FORMAT (int8 widenable), not the exec unit.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _vunpackb(vu: SIMD[.int32, 32]) -> SIMD[.int32, 64]:
    """`Vdd.h = vunpack(Vu.b)` (`V6_vunpackb`): sign-extend 128 bytes -> 128
    hwords (pair), natural order (v0 = bytes 0..63, v1 = 64..127)."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vunpackb.128B",
        SIMD[.int32, 64],
        has_side_effect=False,
    ](vu)


@inline(.always)
def _vcvt_hf_h(vu: SIMD[.int32, 32]) -> SIMD[.int32, 32]:
    """`Vd.hf = vcvt(Vu.h)` (`V6_vcvt_hf_h`): signed int16 -> IEEE fp16."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vcvt.hf.h.128B",
        SIMD[.int32, 32],
        has_side_effect=False,
    ](vu)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _int8_to_f16_native(
    out_f16: Pointer[Float16, MutUnsafeAnyOrigin],
    in8: Pointer[UInt8, MutUnsafeAnyOrigin],
    n_bytes: Int,
):
    """int8 -> f16 (= float(int8_code), scale folded elsewhere), natural order,
    via `vunpackb` + two `vcvt.hf.h`.  `n_bytes` a multiple of 128."""
    var i = 0
    while i < n_bytes:
        var vu = bitcast[.int32, 32](
            in8.unsafe_load[width=128, alignment=HVX_VECTOR_SIZE](i)
        )
        var hh = _vunpackb(vu)
        var f0 = _vcvt_hf_h(hh.slice[32, offset=0]())
        var f1 = _vcvt_hf_h(hh.slice[32, offset=32]())
        out_f16.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
            i, bitcast[.float16, 64](f0)
        )
        out_f16.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
            i + 64, bitcast[.float16, 64](f1)
        )
        i += 128


@__llvm_metadata(`llvm.hexagon_hvx`)
def _int8_to_f16_perchan[
    D: Int,
](
    out_f16: Pointer[Float16, MutUnsafeAnyOrigin],
    in8: Pointer[UInt8, MutUnsafeAnyOrigin],
    deq: Pointer[Float16, MutUnsafeAnyOrigin],
    n_bytes: Int,
):
    """int8 -> f16 with a FROZEN PER-CHANNEL deq `deq[0:D]` (one fp16 per head_dim
    channel, constant across keys): `float(code) * deq[channel]`.

    `vunpackb` + `vcvt.hf.h` + one `vmpy.hf.hf` per 64-lane vector.  Each key row
    is `D` contiguous channels; `n_bytes` (= rows*D) and `D` are multiples of 128,
    so the 128-channel step aligns to `deq[i % D]` / `deq[(i % D) + 64]`.  Unlike
    the per-block widen (`_int8_to_f16_mxblock`) this needs NO scale broadcast --
    the scale is already one fp16 per lane, contiguous in head_dim order, so the
    two 64-lane scale vectors are plain loads.  Per-channel cannot fold into the
    scalar `sf32`/`out_scale` (it varies per channel), so it is applied here in
    the widen; QK/PV then read a fully-dequantized K/V (no fold in the MMA)."""
    var i = 0
    while i < n_bytes:
        var ch = i % D
        var vu = bitcast[.int32, 32](
            in8.unsafe_load[width=128, alignment=HVX_VECTOR_SIZE](i)
        )
        var hh = _vunpackb(vu)
        var f0 = bitcast[.float16, 64](_vcvt_hf_h(hh.slice[32, offset=0]()))
        var f1 = bitcast[.float16, 64](_vcvt_hf_h(hh.slice[32, offset=32]()))
        out_f16.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
            i,
            _vmpy_hf_hf(
                f0, deq.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](ch)
            ),
        )
        out_f16.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
            i + 64,
            _vmpy_hf_hf(
                f1,
                deq.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](ch + 64),
            ),
        )
        i += 128


# ===----------------------------------------------------------------------=== #
# MXINT8 (per-block-32 int8) NATIVE widen + per-block scale multiply.  Unlike
# per-tensor int8 (one scale folded into softmax/output), MXINT8 has a shared
# scale per `mx_block` contiguous head_dim elements, so the scale CANNOT be
# folded -- it varies per block.  The widen becomes: `vunpackb` + `vcvt.hf.h`
# (as int8) then multiply the widened fp16 by a per-block scale broadcast
# vector (one `vmpy.hf.hf` per 64-lane fp16 vector), for BOTH K (into QK) and V
# (into PV).  The scale broadcast vector packs `64/mx_block` block scales across
# a 64-lane vector (e.g. 32 lanes of scale0, 32 of scale1 for mx_block=32).
#
# The broadcast is built ENTIRELY in the vector domain: one hoisted vector load
# of the row's `D/mx_block` fp16 scales, then a `vror` + fixed `vdelta`
# (the vendor `splatNBytes` idiom) to broadcast each block scale across the
# vector, on the PERMUTE/SHIFT unit.  This replaces the earlier per-block scalar
# VTCM load + GPR->vector splat (the dominant convert cost -- a load-use +
# GPR-round-trip stall per block that scaled with block count), dropping the
# convert toward the plain-int8 widen floor.  The `vmpy.hf.hf` runs on the
# MULTIPLY unit, disjoint from the widen's / broadcast's VX/shift unit.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _vmpy_hf_hf(
    a: SIMD[.float16, 64], b: SIMD[.float16, 64]
) -> SIMD[.float16, 64]:
    """`Vd.hf = vmpy(Vu.hf, Vv.hf)` (`V6_vmpy_hf_hf`): IEEE fp16 x fp16 -> fp16.

    Native fp16 `*` does not reliably lower to this (see `fmac_sf_hf`), and the
    `_hf`-only name outputs `qf16` (block-float, garbage when read as IEEE hf);
    the `_hf_hf` name outputs IEEE hf.  Bitcast to the int32 vector the intrinsic
    is typed against (64 fp16 lanes == 32 int32 lanes), same bitwidth."""
    var a_i = bitcast[.int32, 32](a)
    var b_i = bitcast[.int32, 32](b)
    var res = llvm_intrinsic[
        "llvm.hexagon.V6.vmpy.hf.hf.128B",
        SIMD[.int32, 32],
        has_side_effect=False,
    ](a_i, b_i)
    return bitcast[.float16, 64](res)


@inline(.always)
def _vror(vu: SIMD[.int32, 32], rt: Int32) -> SIMD[.int32, 32]:
    """`Vd = vror(Vu, Rt)` (`V6_vror`): rotate the 128-byte vector by `Rt` bytes
    so byte `Rt` moves to lane 0 (`out[i] = in[(i + Rt) mod 128]`).  Permute/
    shift unit.  Used to bring an arbitrary hword to lane 0 before the fixed
    replicate-first-hword `vdelta`."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vror.128B",
        SIMD[.int32, 32],
        has_side_effect=False,
    ](vu, rt)


@inline(.always)
def _vdelta(vu: SIMD[.int32, 32], ctl: SIMD[.int32, 32]) -> SIMD[.int32, 32]:
    """`Vd = vdelta(Vu, Vv)` (`V6_vdelta`): byte permute network on the permute/
    shift unit.  Only ever called here with the fixed `splatFirstNBytes(2)`
    control (`ctl[i] = i & ~1` -> `out[i] = in[i mod 2]`, replicate the first
    hword across the vector), the vendor-proven `QAicHexagonHVX.h:361` idiom."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vdelta.128B",
        SIMD[.int32, 32],
        has_side_effect=False,
    ](vu, ctl)


@inline(.always)
def _splat_hword[src: Int](v: SIMD[.float16, 64]) -> SIMD[.float16, 64]:
    """Broadcasts fp16 lane `src` across all 64 lanes, all on the permute/shift
    unit (no scalar load, no GPR round-trip).  Vendor `splatNBytes(2, ., src)`
    (`QAicHexagonHVX.h:388`): `vror` hword `src` to lane 0, then a fixed `vdelta`
    that replicates the first hword.  `src` comptime => the `vror` amount and the
    `vdelta` control are compile-time constants.

    Folding the rotate into a per-`src` `vdelta` control is bit-identical (the
    delta network does realize `i -> (i & ~1) ^ 2*src`) and one permute op
    instead of two, but it is slower on the SLIDING b=8 rows: it costs a
    hoisted control vector per block and the scheduler spends a packet more on
    the row.  Do not re-derive it -- the vendor idiom wins.
    """
    # splatFirstNBytes(2) control: byte i -> i & ~1  (replicate the first hword).
    comptime CTL = bitcast[.int32, 32](
        std_iota[.uint8, 128]() & SIMD[.uint8, 128](0xFE)
    )
    var vi = bitcast[.int32, 32](v)
    comptime if src != 0:
        vi = _vror(vi, Int32(src * 2))
    return bitcast[.float16, 64](_vdelta(vi, CTL))


@inline(.always)
def _mxblock_row[
    D: Int,
    BS: Int,
](
    out_f16: Pointer[Float16, MutUnsafeAnyOrigin],
    in8: Pointer[UInt8, MutUnsafeAnyOrigin],
    sv: SIMD[.float16, 64],
    row_off: Int,
):
    """One KV row of `_int8_to_f16_mxblock`: widen `D` int8 codes and multiply
    each 64-lane fp16 vector by its `BS`-block scale, broadcast out of `sv` (the
    row's `D/BS` block scales in lanes [0, D/BS))."""
    comptime CHUNKS = D // 128
    comptime BLK_PER_VEC = 64 // BS
    comptime SB = D // BS
    comptime LANE64 = std_iota[.int32, 64]()
    comptime for c in range(CHUNKS):
        var off = row_off + c * 128
        var vu = bitcast[.int32, 32](
            in8.unsafe_load[width=128, alignment=HVX_VECTOR_SIZE](off)
        )
        var hh = _vunpackb(vu)
        var f0 = bitcast[.float16, 64](_vcvt_hf_h(hh.slice[32, offset=0]()))
        var f1 = bitcast[.float16, 64](_vcvt_hf_h(hh.slice[32, offset=32]()))
        # Block index at the start of each 64-lane vector (comptime).
        comptime blk0 = (c * 128) // BS
        comptime blk1 = (c * 128 + 64) // BS
        # Broadcast each block scale across the vector on the permute unit (vs a
        # scalar load + GPR splat), merged across sub-blocks by the comptime
        # lane predicate.  Same values/lanes as a `scale[srow + blk]` scalar
        # load -> bit-identical `vmpy` operands.
        var s0 = _splat_hword[blk0](sv)
        comptime for kk in range(1, BLK_PER_VEC):
            s0 = LANE64.ge(SIMD[.int32, 64](kk * BS)).select(
                _splat_hword[blk0 + kk](sv), s0
            )
        out_f16.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
            off, _vmpy_hf_hf(f0, s0)
        )
        # BS >= 128: both 64-lane halves of this 128-int8 chunk fall inside ONE
        # scale block (`blk1 == blk0`), so reuse the broadcast built for `f0` --
        # one `_splat_hword` per chunk instead of two, bit-identical (`s1` would
        # be the same vector).  This amortizes the permute-unit scale build
        # across the 2 fp16 vectors that share the block scale.  BS <= 64: the
        # two halves span different blocks -> build `s1` separately.
        comptime if blk1 == blk0:
            out_f16.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                off + 64, _vmpy_hf_hf(f1, s0)
            )
        else:
            var s1 = _splat_hword[blk1](sv)
            comptime for kk in range(1, BLK_PER_VEC):
                s1 = LANE64.ge(SIMD[.int32, 64](kk * BS)).select(
                    _splat_hword[blk1 + kk](sv), s1
                )
            out_f16.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                off + 64, _vmpy_hf_hf(f1, s1)
            )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _int8_to_f16_mxblock[
    D: Int,
    BS: Int,
    scale_group: Int = 64,
](
    out_f16: Pointer[Float16, MutUnsafeAnyOrigin],
    in8: Pointer[UInt8, MutUnsafeAnyOrigin],
    scale: Pointer[Float16, MutUnsafeAnyOrigin],
    rows: Int,
):
    """MXINT8 int8 -> f16 with a per-`BS`-block scale multiply.  `scale` is a
    per-(row, block) table `[rows][D/BS]` fp16 (each row = one KV token's own
    per-block absmax scales), so row `r`'s block `b` scale is `scale[r*(D/BS)+b]`.
    Widen via `vunpackb` + `vcvt.hf.h`, then multiply each 64-lane fp16 vector by
    a scale broadcast built from `64/BS` block scales.  Block indices are
    comptime (D, BS comptime; chunks tile the row), so no runtime modulo.

    The scale broadcast is built entirely in the vector domain: one hoisted
    vector load of the row's `D/BS` fp16 scales, then `_splat_hword` (a
    permute-unit `vror` + fixed `vdelta`) to broadcast each block scale across a
    64-lane vector, merged across sub-blocks by the comptime lane predicate.
    This produces the SAME fp16 value in the SAME lanes as a per-block
    `scale[srow + blk]` scalar load would, so the `vmpy.hf.hf` operands -- and
    thus the output -- are bit-identical to a per-element scale multiply; it just
    removes the per-block scalar VTCM load + GPR->vector splat that dominated the
    convert.  The width=64 scale load over-reads `(64 - D/BS)` fp16 past the last
    row into the padded scratch tail; those lanes are never selected into `out`.

    `scale_group` is how many CONSECUTIVE rows share ONE scale-table load: a
    `width=64` load spans `64/SB` rows of the `[rows][SB]` table, so above 1 the
    load is hoisted to the group and each row rotates its own `SB` scales down
    to lane 0 with a runtime `vror` (a register amount, so no unrolling).
    `scale_group == 1` emits the pre-change one-load-per-row code, instruction
    for instruction.  Bit-identical either way: the same `scale[srow + blk]`
    value lands in the same lanes, so the `vmpy` operands are unchanged.

    Why it pays, and why only at a LARGE group: at `D=256, BS=128` the row body
    is 12 VLIW packets and the per-row scale load holds a packet of its own
    (nothing else can issue with it -- one HVX load per packet, and both scale
    splats depend on it); hoisting it leaves 9.  But the group loop itself has
    a fixed cost per group, so the trade only pays when a group spans the
    whole per-thread row slice.  Measured on SLIDING b=8, paired, against an
    identical-binary null: `64` (capped to 32 rows here, one load per widen
    call) wins, `4` ties and `2` loses.  Keep the default at the cap.
    """
    comptime SB = D // BS  # per-head_dim block count == scale row stride
    # Rows per hoisted scale load, capped by what one `width=64` load spans.
    comptime ROWS_PER_SV = scale_group if scale_group < 64 // SB else 64 // SB
    comptime if ROWS_PER_SV == 1:
        var r = 0
        while r < rows:
            # One vector load of the row's `SB` fp16 block scales (replaces the
            # per-block scalar VTCM load + splat).  Lanes [SB, 64) are past the
            # row (over-read into the padded scratch tail), never selected.
            _mxblock_row[D=D, BS=BS](
                out_f16, in8, scale.unsafe_load[width=64](r * SB), r * D
            )
            r += 1
    else:
        var r = 0
        while r < rows:
            # One load per `ROWS_PER_SV` rows.  The over-read stays inside the
            # scratch tail pad on the same bound as above: a group base is never
            # above the last row's base, so the highest byte read is unchanged.
            var sv_group = bitcast[.int32, 32](
                scale.unsafe_load[width=64](r * SB)
            )
            var g_end = r + ROWS_PER_SV
            if g_end > rows:
                g_end = rows
            var lane = 0
            while r < g_end:
                # Rotate this row's `SB` scales down to lanes [0, SB) so the
                # comptime block splats are unchanged.  `vror` takes a runtime
                # byte amount, so the row loop needs no unrolling.
                _mxblock_row[D=D, BS=BS](
                    out_f16,
                    in8,
                    bitcast[.float16, 64](_vror(sv_group, Int32(lane * 2))),
                    r * D,
                )
                lane += SB
                r += 1


# Per-tile timestamps in `tile_ts_buf` (single-batch profile). SEVEN slots per
# tile, vs `TILE_TS_STAMPS = 4` in the fp16 twin: the extra slots isolate the
# per-tile byte->f16 widen AND split softmax vs correction vs PV. That is why
# this stride stays local instead of being imported with the other constants --
# two benchmarks index `tile_ts_buf` with it, so reconciling the two stamp
# layouts is a bench-visible change, not part of an NFC merge.
#   slot jt*7 + 0: top of tile loop body (before DMA wait barrier)
#   slot jt*7 + 1: just after the within-NSP barrier (DMA wait observed
#                  from HVX's side -- equals barrier wait time for HVX)
#   slot jt*7 + 2: after the per-tile widen of K+V -> f16 scratch
#   slot jt*7 + 3: after the gi==0 head's QK score (`_dec_mma_qk`)
#   slot jt*7 + 4: after the gi==0 head's lazy-rescale correction
#   slot jt*7 + 5: after the gi==0 head's softmax (vector exp)
#   slot jt*7 + 6: after the gi==0 head's PV GEMV (`_dec_mma_pv`)
# Per-tile diffs: (s1-s0)=DMA-wait, (s2-s1)=widen (K+V, once/tile, shared
# across heads), (s3-s2)=QK, (s4-s3)=correction, (s5-s4)=softmax, (s6-s5)=PV
# (all for one head). (s0 of tile k+1 - s0 of tile k)=full per-tile duration;
# the remainder (tail) = the other group heads + post-tile barrier + next-tile
# DMA submit.
# Buffer size = num_cores * MAX_PROFILED_TILES * 7 * 8 bytes.
comptime TILE_TS_SLOTS_PER_CORE_QUANT: Int = MAX_PROFILED_TILES * 7


@inline(.always)
def _dec_scale_prime[
    PRIME: Int,
    SB: Int,
    scale_row_stride: Int,
    BN: Int,
    # See `_dec_prologue_dma`.
    selected_block_count: Int = 0,
](
    thread_id: UInt32,
    scale_k_base: Pointer[Float16, MutUnsafeAnyOrigin],
    scale_v_base: Pointer[Float16, MutUnsafeAnyOrigin],
    MXS_K_addr: Array[Int, P_STAGES_DEC_PAGED],
    MXS_V_addr: Array[Int, P_STAGES_DEC_PAGED],
    mut MXS_K_handles: Array[UInt32, P_STAGES_DEC_PAGED],
    mut MXS_V_handles: Array[UInt32, P_STAGES_DEC_PAGED],
    scale_paged_meta: PagedTileMeta,
    kv_len_b: Int,
    tile_base: Int,
    tile_count: Int,
    sparse: Pointer[UInt32, MutUnsafeAnyOrigin] = Pointer[
        UInt32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """MXINT8-only: prime the per-block-scale prefetch ring (`PRIME` tiles).

    Mirrors the K/V-byte prime in `_dec_prologue_dma`, but for the paged
    per-(token, block) scale tiles (`SB = D/mx_block` fp16 per row).  Moving the
    scale DMA into the same ring as the K/V bytes lets tile k's scales arrive
    during tile k-1 compute, so the tile-top scale wait is a no-op instead of
    the old inline submit+wait (100% exposed).  DMA-only role -- caller gates
    with `if is_dma:` and `comptime if kv_is_mxint8:`.
    """
    var n_prefetch = tile_count
    if n_prefetch > PRIME:
        n_prefetch = PRIME
    for pi in range(n_prefetch):
        var pi_start = _kv_tile_start[selected_block_count, BN](
            tile_base + pi, sparse
        )
        var pi_rows = BN
        if pi_start + pi_rows > kv_len_b:
            pi_rows = kv_len_b - pi_start
        if pi_rows <= 0:
            continue
        var k_s_src = _kv_dma_src[paged=True, elem_bytes=2](
            scale_k_base.unsafe_bitcast[UInt8](),
            0,
            pi_start,
            scale_row_stride,
            scale_paged_meta,
        )
        var v_s_src = _kv_dma_src[paged=True, elem_bytes=2](
            scale_v_base.unsafe_bitcast[UInt8](),
            0,
            pi_start,
            scale_row_stride,
            scale_paged_meta,
        )
        var k_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=MXS_K_addr[pi]
        )
        var v_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=MXS_V_addr[pi]
        )
        MXS_K_handles[pi] = DMAOps.submit_2d_unsafe(
            thread_id,
            k_s_src,
            k_dst,
            UInt32(pi_rows),
            UInt32(SB * 2),
            UInt32(SB * 2),
            UInt32(scale_row_stride * 2),
            True,
            0,
        )
        MXS_V_handles[pi] = DMAOps.submit_2d_unsafe(
            thread_id,
            v_s_src,
            v_dst,
            UInt32(pi_rows),
            UInt32(SB * 2),
            UInt32(SB * 2),
            UInt32(scale_row_stride * 2),
            True,
            0,
        )


@inline(.always)
def _dec_scale_prefetch_next[
    DIST: Int,
    SB: Int,
    scale_row_stride: Int,
    BN: Int,
    # See `_dec_prologue_dma`.
    selected_block_count: Int = 0,
](
    thread_id: UInt32,
    scale_k_base: Pointer[Float16, MutUnsafeAnyOrigin],
    scale_v_base: Pointer[Float16, MutUnsafeAnyOrigin],
    MXS_K_addr: Array[Int, P_STAGES_DEC_PAGED],
    MXS_V_addr: Array[Int, P_STAGES_DEC_PAGED],
    mut MXS_K_handles: Array[UInt32, P_STAGES_DEC_PAGED],
    mut MXS_V_handles: Array[UInt32, P_STAGES_DEC_PAGED],
    scale_paged_meta: PagedTileMeta,
    kvi: Int,
    kv_len_b: Int,
    tile_base: Int,
    tile_count: Int,
    sparse: Pointer[UInt32, MutUnsafeAnyOrigin] = Pointer[
        UInt32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
):
    """MXINT8-only: submit the next tile's per-block scales.

    Mirrors `_dec_prefetch_next`, including its `DIST` prefetch distance, its
    ordinal tile index and its call site: these two descriptors carry only
    1 KiB each, so their submit cost is pure per-descriptor overhead
    -- exactly what made block-scaled MXINT8 lose to the scale-free int8 path.
    DMA-only role -- caller gates with `if is_dma:` and
    `comptime if _needs_scale_ring:`.
    """
    var next_kvi = kvi + DIST
    if next_kvi < tile_count:
        var slot = next_kvi % P_STAGES_DEC_PAGED
        var next_start = _kv_tile_start[selected_block_count, BN](
            tile_base + next_kvi, sparse
        )
        var next_rows = BN
        if next_start + next_rows > kv_len_b:
            next_rows = kv_len_b - next_start
        if next_rows > 0:
            var k_s_src = _kv_dma_src[paged=True, elem_bytes=2](
                scale_k_base.unsafe_bitcast[UInt8](),
                0,
                next_start,
                scale_row_stride,
                scale_paged_meta,
            )
            var v_s_src = _kv_dma_src[paged=True, elem_bytes=2](
                scale_v_base.unsafe_bitcast[UInt8](),
                0,
                next_start,
                scale_row_stride,
                scale_paged_meta,
            )
            var k_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=MXS_K_addr[slot]
            )
            var v_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=MXS_V_addr[slot]
            )
            MXS_K_handles[slot] = DMAOps.submit_2d_unsafe(
                thread_id,
                k_s_src,
                k_dst,
                UInt32(next_rows),
                UInt32(SB * 2),
                UInt32(SB * 2),
                UInt32(scale_row_stride * 2),
                True,
                0,
            )
            MXS_V_handles[slot] = DMAOps.submit_2d_unsafe(
                thread_id,
                v_s_src,
                v_dst,
                UInt32(next_rows),
                UInt32(SB * 2),
                UInt32(SB * 2),
                UInt32(scale_row_stride * 2),
                True,
                0,
            )


@always_inline
def _decode_item_count[
    engage_unit: Bool, sparse: Bool, unit_slots: Int, n_kv_heads: Int
](batch_size: Int, rows: Int) -> Int:
    """Items the decode loop runs: the requests of a dense launch, the query
    rows of a sparse launch, the waves of unit slots when units are on."""
    comptime if engage_unit:
        return ceildiv(rows * n_kv_heads, unit_slots)
    elif sparse:
        return rows
    else:
        return batch_size


@always_inline
def _request_of_row(
    q_offs: Pointer[UInt32, MutUnsafeAnyOrigin], row: Int
) -> Int:
    """The request that holds query row `row`."""
    var request = 0
    while Int(q_offs.unsafe_offset(request + 1)[]) <= row:
        request += 1
    return request


@always_inline
def _item_request[row_walk: Bool](item: Int, row_request: Int) -> Int:
    """The request of loop item `item`: the item itself unless rows are walked.
    """
    comptime if row_walk:
        return row_request
    else:
        return item


@always_inline
def _key_group[engage_unit: Bool, slice_cores: Int](core_id: Int) -> Int:
    """The core's place in the tree over a unit's cores: the core itself unless
    units are on, where `slice_cores` cores share a unit."""
    comptime if engage_unit:
        return core_id & (slice_cores - 1)
    else:
        return core_id


@always_inline
def _is_tree_root[
    engage_unit: Bool, slice_cores: Int, num_cores: Int
](core_id: Int, unit_live: Bool) -> Bool:
    """Whether this core stores the unit's result: the last core of the tree,
    and only for a unit that exists (a slot past the last unit has none)."""
    comptime if engage_unit:
        return (core_id & (slice_cores - 1)) == slice_cores - 1 and unit_live
    else:
        return core_id == num_cores - 1


@inline(.always)
def fa_decode_hvx_ragged_paged_fp8[
    dtype: DType,
    //,
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    page_size: Int,
    max_batch: Int = _FA_PAGED_MAX_BATCH,
    max_lut_pages_per_seq: Int = _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    local_window: Int = 0,
    num_hvx_threads: Int = FA_DECODE_NUM_HVX,
    load_thread_id: Int = FA_DECODE_LOAD_THREAD_ID,
    # QK GEMV path selector. True (default) = packed 4-way reduce
    # (`_dec_mma_qk` fast path); False = reference per-key reduce. Kept as a
    # comptime flag so the reference path stays available as an A/B baseline
    # and a fallback.
    packed_qk: Bool = True,
    # KV byte format selector for the per-tile upcast: False (default) = E4M3UZ
    # fp8 via the 16-op `vlut16` table; True = int8 via the ~3-op NATIVE widen
    # (`vunpackb` + `vcvt.hf.h`), with the block dequant scale folded into
    # `qk_scale` (K) and `out_scale` (V).  A/B lever for "format, not exec unit".
    kv_is_int8: Bool = False,
    # MXINT8 (per-`mx_block` int8) selector.  Overrides `kv_is_int8` when set:
    # NATIVE widen then multiply by a per-block scale (`mx_scale`) that CANNOT
    # be folded (varies per block), one `vmpy.hf.hf` per 64-lane vector for K
    # and V.  A/B lever for "how much does the un-foldable per-block multiply
    # cost vs the per-tensor folded int8?".
    kv_is_mxint8: Bool = False,
    mx_block: Int = 32,
    # MXINT8 and per-token: page `mx_scale` through the table that
    # `selected_blocks` carries, whose page ids can differ from those of
    # `kv_lookup_table`. False reads the scales through `kv_lookup_table`.
    scales_lut: Bool = False,
    # PER-HEAD int8 selector.  Like `kv_is_int8` (NATIVE scale-free widen), but
    # the dequant scale is CONSTANT per kv-head (one value per head, invariant
    # across tokens AND head_dim), so it folds into `sf32`/`out_scale` per head
    # -- exactly the per-tensor fold generalized from 1 constant to Hkv
    # constants.  Mutually exclusive with `kv_is_mxint8`; the per-head deqs come
    # from the resident `perhead_scale` table (see below), read once per head.
    kv_is_perhead_int8: Bool = False,
    # PER-CHANNEL int8 selector.  Like `kv_is_perhead_int8` but the FROZEN deq is
    # a D-VECTOR per kv-head (one fp16 per head_dim CHANNEL), so it CANNOT fold to
    # a scalar `sf32`/`out_scale`; it is applied in the per-tile widen
    # (`_int8_to_f16_perchan`, one `vmpy.hf.hf` per 64-lane vector, no broadcast
    # since the scale is contiguous per channel), leaving QK/PV to read a
    # fully-dequantized K/V (no MMA fold -- correctness-first; the K->query /
    # V->PV-partial fold is a follow-up perf lever).  The per-channel D-vectors
    # are DMA'd resident from the reused `perhead_scale` table
    # (`[num_layers, 2, Hkv, head_dim]`).  Mutually exclusive with mxint8 /
    # perhead / pertoken.
    kv_is_perchan_int8: Bool = False,
    # PER-TOKEN int8 selector.  NATIVE scale-free widen (same as per-tensor), but
    # the dequant scale is per-(token, kv-head) -- CONSTANT across head_dim,
    # VARIES per key.  It therefore cannot fold into the launch-constant
    # `sf32`/`out_scale` (those are constant across keys); instead the per-key K
    # deq multiplies the QK score column (before the softmax max) and the per-key
    # V deq multiplies the softmax probability column (before PV, leaving the
    # denominator `l` unscaled).  Scales are DMA'd through the same paged ring as
    # MXINT8 but with `_SB == 1` (one fp16 per key per K/V).  A/B lever for "does
    # a per-key foldable-looking scale beat per-block, or does the per-head PV
    # probability fold blow up?".  Mutually exclusive with mxint8 / perhead.
    kv_is_pertoken_int8: Bool = False,
    instrumented: Bool = False,
    crouton_io: Bool = False,
    lazy_rescale_threshold: Float32 = 5.5,
    # Bound the walked tile range by the sliding window instead of starting at
    # tile 0. Only has an effect where `local_window > 0`; GLOBAL folds to the
    # historical range at compile time. Kept as a flag so a bench can hold
    # both arms in one binary. See the fp16 twin for the exactness argument.
    sliding_window_tile_bound: Bool = True,
    # ACROSS-HEADS kv slice. Every core takes a DISTINCT slice of the tile
    # range and computes partials for ALL heads against it; the per-head
    # partials are then reduced over the cores by a binary tree. At the TP=4
    # GLOBAL shard `n_kv_heads == 1`, so today's `n_heads` active cores stream
    # the SAME K/V bytes `n_heads` times over while the rest of the part is
    # idle -- the slice removes that redundancy outright and halves per-core
    # compute as well. Requires `n_kv_heads == 1`: a core computing every head
    # must hold the kv of every head's kv-head, and with more kv-heads that
    # multiplies the per-core DMA instead of dividing the aggregate. See the
    # fp16 twin, which this mirrors; the reduce arithmetic is shared with it.
    kv_slice_across_heads: Bool = True,
    # Unit slots, as the fp16 kernel (`fa_decode_hvx_ragged_paged`):
    # `hvx_unit_cores` cores share one (token, KV head) unit. 0 = off.
    hvx_unit_cores: Int = 0,
    # A/B arms for the PV-accumulator seeding, all four BIT-IDENTICAL:
    #   0 = production: `po` zero-filled at the call site, seeded by
    #       `_dec_correction` with runtime `for` loops;
    #   1 = the two seeding loops become `comptime for`;
    #   2 = drop the dead `fill=0` (every element is overwritten before use);
    #   3 = seed inside `_dec_mma_pv` from a scalar factor, unconditionally
    #       scaled, so the accumulator's live range does not span
    #       `_dec_softmax`.
    # Measured on the fp16 twin (where decode is DDR-bound) as losses, and
    # dropped there. On int8 the tile moves half the bytes and is
    # compute-bound, and all three flip sign: over the two production shards x
    # {b1, b8} x 7 depths, paired against a null control, every arm wins on
    # every cell and arm 3 wins most. Arm 3 is the default; every numeric-gate
    # row is byte-identical to arm 0.
    po_seed_variant: Int = 3,
    # THE PV LANE-ORDER SWITCH. True consumes the packed-fp16 probabilities
    # with one `fmac_sf_hf` per (key, dim-chunk); False is the nine-op fp32
    # widen. It is all-or-none across five call sites here (`_dec_softmax`,
    # `_dec_mma_pv`, both `_dec_store_reduced` and `_dec_epilogue`), because
    # `_dec_epilogue` is what undoes the MAC's even/odd lane split -- it
    # already carries the un-permute behind this same flag, so nothing new is
    # needed there.
    #
    # This path shipped `False` while the half-precision twin shipped the
    # default `True`, which left the 9-op accumulate on the quantised arm
    # only. Switching it, paired in ONE binary against an identical-binary
    # null, is faster on almost every GLOBAL and SLIDING cell, and the gain
    # grows with KV depth on GLOBAL. PV is per-head work, so under the
    # across-heads slice (`group_count == n_heads`) the saving is taken once
    # per head: without the slice the same arm gains much less.
    #
    # Not bit-identical to `False`: the MAC reassociates the PV sum, so the
    # gate is the same tolerance the half-precision arm holds, not `ndiff=0`.
    # It does not cost accuracy either: against the same half-precision
    # reference both arms read `max_abs_err` 3.2e-4..3.8e-4 at `ref_max` ~0.1
    # over 84 gate rows, i.e. the reassociation is below the quantization
    # error it sits inside.
    pv_fmac: Bool = True,
    # KV rows that share ONE `width=64` load of the MXINT8 per-block scale
    # table (see `_int8_to_f16_mxblock`).  The default is capped there at the
    # rows one load spans, which at the production shards is the whole
    # per-thread row slice -- one load per widen call instead of one per row,
    # measured faster on SLIDING b=8 and bit-identical.
    # 1 restores the pre-change one-load-per-row code; small groups LOSE (the
    # dose-response is in `bench_fa_decode_int8_ab_sweep`).
    mx_scale_group: Int = 64,
    # See `flash_attention_ragged_paged` for the convention. Same semantics
    # on the decode kernel because q_len==1 dispatch can hit it at first
    # iter (cache_lengths==0) or steady-state (cache_lengths already set
    # by the cache manager).
    _is_cache_length_accurate: Bool = False,
    # Sparse attention; see `fa_decode_hvx_ragged_paged`. 0 = dense.
    selected_block_count: Int = 0,
](
    q: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_blocks: Pointer[UInt8, MutUnsafeAnyOrigin],
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Scalar[dtype],
    # E4M3UZ dequant LUT: 16 x 64 hwords (PRM-shuffled), dequant-scale baked in
    # host-side.  DMA'd to VTCM once at kernel start; read by the per-tile vlut
    # upcast.  See `_e4m3uz_to_f16_vlut`.
    deq_table: Pointer[Float16, MutUnsafeAnyOrigin],
    # int8-KV dequant scales, folded so the widen stays a pure convert:
    # qk_scale multiplies the softmax scale (K block scale); out_scale
    # multiplies the output normalization (V block scale).  Both 1.0 (no-op)
    # for the E4M3UZ path (which bakes real values into the table).
    qk_scale: Float32 = 1.0,
    out_scale: Float32 = 1.0,
    # MXINT8 per-head_dim-block scale table (`D/mx_block` fp16 entries, shared
    # across rows in this bench).  DMA'd resident to VTCM once at kernel start;
    # read once per block by the per-tile widen.  Dangling for the fp8 / int8 /
    # fp16 paths (unused).
    mx_scale: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # PER-HEAD int8 dequant table: resident `[num_layers, 2, Hkv]` fp16 (K deqs
    # then V deqs per layer).  This layer's `2*Hkv` scalars are DMA'd to VTCM
    # once at kernel start (like `deq_table`) and read once per head-group --
    # avoids the host-scratch DDR-read hang.  Dangling for the fp8 / int8 /
    # mxint8 / fp16 paths.  Sourced from the reused `kv_scales` input by the
    # dispatch (no new graph operand).
    perhead_scale: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin] = Pointer[
        UInt64, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin] = Pointer[
        UInt64, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # `[n_kv_heads, batch_size, selected_block_count]`; see
    # `fa_decode_hvx_ragged_paged`. With `scales_lut`, which excludes a sparse
    # walk, the page table of `mx_scale` instead, the uint32 ids of a
    # `kv_lookup_table`.
    selected_blocks: Pointer[Int32, MutUnsafeAnyOrigin] = Pointer[
        Int32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # Query rows in the launch (`q_offsets[batch_size]`); 0 = `batch_size`. A
    # launch may omit `selected_blocks` and this only for a dense instantiation:
    # device kernels get no parameter defaults.
    total_rows: Int = 0,
):
    """Paged-KV FA decode (q_len=1 per batch, GQA-aware, on HVX)."""
    comptime D = head_dim
    comptime D_VEC = D // 64
    comptime assert (
        D_VEC * 64 == D
    ), "fa_decode_hvx_ragged_paged: head_dim must be a multiple of 64"
    # The per-tile vlut upcast processes 128 fp8 bytes -> 128 f16 per step over
    # each HVX thread's contiguous key-slice ((conv_key_end-conv_key_begin)*D bytes), so that byte
    # count must be a multiple of 128 for any key-slice size => head_dim must be
    # a multiple of 128 (holds for gemma4 D=256/512).
    comptime assert (
        D % 128 == 0
    ), "fp8 vlut upcast requires head_dim to be a multiple of 128"
    comptime DT = size_of[Scalar[dtype]]()
    comptime DT_KV = 1  # e4m3 fp8 KV cache: 1 byte/elem (halves DDR + VTCM).
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime group_size = H // Hkv
    comptime NHVX = num_hvx_threads
    comptime THREAD_MASK = UInt32(((1 << NHVX) - 1) | (1 << load_thread_id))
    comptime BN = BN_DEC_PAGED
    comptime P_STAGES = P_STAGES_DEC_PAGED

    comptime assert (
        BN <= page_size
    ), "BN_DEC_PAGED must be <= page_size so each tile fits in one page"
    comptime assert (
        page_size % BN == 0
    ), "page_size must be a multiple of BN so tiles never straddle pages"
    comptime assert NHVX > 0, "decode requires at least one HVX thread"
    comptime assert (
        load_thread_id >= NHVX
    ), "decode load thread must be outside the HVX compute team"
    # Alignment contract for every `alignment=HVX_VECTOR_SIZE` vector access in
    # this kernel's helpers. Three dtypes share one derivation, because they all
    # index a whole number of `D`-element rows plus a whole number of 64-lane
    # chunks off a 2048 B allocator base:
    #   * int8 KV ring tile (`DT_KV` = 1 B): `key * D`, `r * D + c * 128`, `i`;
    #   * fp16 widened K/V scratch and Q (2 B): `key * D + vi * 64`;
    #   * fp32 running state / score buffer (4 B): `(gi * NHVX + tidx) * D +
    #     vi * 64`, or a `PACKED_KEYS_DEC`-sized score slice.
    # `vi * 64` is one HVX vector at fp16 and two at fp32, so each promise
    # reduces to the row stride `D * size_of[<elem>]()` being a multiple of one
    # HVX vector. `DT_KV` is the smallest of the three, so asserting it covers
    # all three -- comptime, with NO dependence on NHVX or on any runtime key
    # index. A future head_dim that breaks it must fail the build here rather
    # than silently mis-address on hardware we cannot test.
    comptime assert (D * DT_KV) % HVX_VECTOR_SIZE == 0, (
        "fp8 decode alignment contract: head_dim * KV element size must be a"
        " multiple of HVX_VECTOR_SIZE"
    )
    comptime MAX_HEADS_PER_GROUP = group_size

    # HSD-ragged Q/O row strides; paged-block kv row stride is per-Hkv*D.
    comptime q_row_stride_elems = H * D
    comptime o_row_stride_elems = H * D
    comptime kv_row_stride_elems = Hkv * D

    comptime Q_OFFSETS_BYTES = (max_batch + 1) * 4
    comptime CACHE_LEN_BYTES = max_batch * 4
    comptime _NUM_LUT_BYTES = max_batch * max_lut_pages_per_seq * 4
    comptime assert not scales_lut or (
        (kv_is_mxint8 or kv_is_pertoken_int8) and selected_block_count == 0
    ), "scales_lut pages the scales of a dense MXINT8 or per-token cache"
    # The scale page table follows the value page table in one allocation.
    comptime LUT_BYTES = _NUM_LUT_BYTES * (2 if scales_lut else 1)

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    # Match fp16 decode: AI200 launches T0-T7 + T8, T7 retires before the first
    # barrier, T0-T6 compute, and T8 performs all Q/K/V loads.
    var is_dma = thread_id == UInt32(load_thread_id)
    var is_hvx = thread_id < UInt32(NHVX)
    var tidx = Int(thread_id)

    if not is_hvx and not is_dma:
        return

    comptime if instrumented:
        if tidx == 0:
            ts_buf.unsafe_offset(
                core_id * TS_SLOTS_PER_CORE + 0
            )[] = read_cycle_counter()

    # A sparse launch that cannot run aborts: an unwritten output would pass
    # for a result. A device-kernel launch does not deliver parameter defaults,
    # so `selected_blocks` and `total_rows` may be omitted from a launch only
    # when `selected_block_count == 0`; they are read under that comptime gate
    # alone.
    comptime if selected_block_count > 0:
        if (
            batch_size > max_batch
            or batch_size <= 0
            or max_pages_per_seq > max_lut_pages_per_seq
        ):
            _launch_fatal[
                "sparse decode: batch size or page table beyond the kernel"
                " limits\n"
            ]()
            return
        if total_rows > SPARSE_MAX_QUERY_ROWS:
            _launch_fatal[
                "sparse decode: query rows beyond SPARSE_MAX_QUERY_ROWS\n"
            ]()
            return
    if batch_size <= 0:
        return
    # A launch past these caps aborts: an unwritten output would pass for a
    # result.
    if not fa_paged_table_fits(
        batch_size, max_pages_per_seq, max_batch, max_lut_pages_per_seq
    ):
        _launch_fatal[
            "fa decode: batch size or page table beyond the kernel limits\n"
        ]()
        return

    # ---- Head distribution. ----
    # ACROSS-HEADS gate, identical to the fp16 twin's. A binary tree over
    # `num_cores` cores needs `log2(num_cores)` rounds and `num_cores - 1`
    # edges, one syncpoint each, so the core count must be a power of two no
    # larger than `_DEC_MC_SYNCPOINTS + 1`. `n_kv_heads == 1` is what makes the
    # redundancy real (every head reads the same kv-head).
    comptime _DEC_TREE_ROUNDS = (
        4 if num_cores
        == 16 else 3 if num_cores
        == 8 else 2 if num_cores
        == 4 else 1 if num_cores
        == 2 else 0
    )
    comptime engage_unit = (
        hvx_unit_cores > 0
        and hvx_unit_cores.is_power_of_two()
        and hvx_unit_cores <= num_cores
        and (num_cores - 1 <= _DEC_MC_SYNCPOINTS)
    )
    comptime assert hvx_unit_cores == 0 or engage_unit, (
        "hvx_unit_cores must be a power of two no larger than num_cores and"
        " the across-heads tree must fit the syncpoints"
    )
    comptime SLICE_CORES = hvx_unit_cores if engage_unit else num_cores
    comptime UNIT_SLOTS = num_cores // SLICE_CORES
    comptime SLICE_ROUNDS = (
        Int(log2_floor(hvx_unit_cores)) if engage_unit else _DEC_TREE_ROUNDS
    )
    comptime engage_slice = engage_unit or (
        kv_slice_across_heads
        and (n_kv_heads == 1)
        and (n_heads <= num_cores)
        and (_DEC_TREE_ROUNDS > 0)
        and ((1 << _DEC_TREE_ROUNDS) == num_cores)
        and (num_cores - 1 <= _DEC_MC_SYNCPOINTS)
    )
    comptime SLICE_MIN_TILES = num_cores * _DEC_SLICE_MIN_TILES_MULT
    var h_start: Int
    var h_end: Int
    comptime if engage_slice:
        # Every core stays: the head range and the tile slice are decided per
        # BATCH below, because whether the slice is worth taking depends on
        # that batch's live tile count. These two are placeholders.
        h_start = 0
        h_end = n_heads
    else:
        # Chunked head distribution (matches committed fa_decode_hvx).
        var heads_per_core, heads_remainder = divmod(n_heads, num_cores)
        h_start = core_id * heads_per_core + (
            core_id if core_id < heads_remainder else heads_remainder
        )
        h_end = h_start + heads_per_core
        if core_id < heads_remainder:
            h_end += 1
        if h_start >= n_heads:
            return

    # ---- VTCM allocation. ----
    var vtcm = VTCMAllocator[DefaultAlignment=HMX_ALIGNMENT]()
    # Multicast dst offsets are measured from the device's VTCM base.
    var vtcm_origin = Int(vtcm.base)
    var qoffs_raw = vtcm.alloc[alignment=8](Q_OFFSETS_BYTES)
    var clens_raw = vtcm.alloc[alignment=8](CACHE_LEN_BYTES)
    var lut_raw = vtcm.alloc[alignment=8](LUT_BYTES)
    var sparse_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    comptime SPARSE_STRIDE = _sparse_meta_stride[selected_block_count]()
    comptime if selected_block_count > 0:
        sparse_raw = vtcm.alloc[alignment=8](
            SPARSE_MAX_QUERY_ROWS * n_kv_heads * SPARSE_STRIDE * 4
        )
    var Q_v_base = vtcm.alloc(MAX_HEADS_PER_GROUP * D * DT)
    var K_rm_addr = Array[Int, P_STAGES](fill=Int(0))
    var V_rm_addr = Array[Int, P_STAGES](fill=Int(0))
    for _s in range(P_STAGES):
        K_rm_addr[_s] = Int(vtcm.alloc(BN * D * DT_KV))
    for _s in range(P_STAGES):
        V_rm_addr[_s] = Int(vtcm.alloc(BN * D * DT_KV))
    # E4M3UZ dequant LUT + single-buffer f16 K/V scratch (one tile each).  The
    # fp8 K/V ring stays fp8 (halved DDR DMA); the vlut upcast writes these f16
    # tiles once per (b, kv_h, kvi) and every group head reads them, so a single
    # buffer suffices (overwritten next tile; each HVX thread converts exactly
    # its own key-slice, so no cross-thread barrier is needed after convert).
    var DEQ_v = vtcm.alloc(DEQ_TABLE_HWORDS * 2)
    # MXINT8 per-block scale table (D/mx_block fp16), resident.  Allocated only
    # when kv_is_mxint8 (comptime) so the fp8 / int8 paths keep their layout.
    # MXINT8 per-token scales: one K + one V tile buffer, BN rows x D/mx_block
    # fp16 each, DMA'd from the paged scale buffer once per tile (all group
    # heads share the tile). Not a resident per-head table -- per-(token, block).
    # Per-head_dim block count for the paged scale ring.  MXINT8: D/mx_block.
    # PER-TOKEN: 1 (a single fp16 scale per key, constant across head_dim).
    comptime _SB = 1 if kv_is_pertoken_int8 else D // mx_block
    # Both MXINT8 and PER-TOKEN stream per-(token, block) scales through the same
    # paged scale ring and apply them inside the widen (`_int8_to_f16_mxblock`):
    # MXINT8 uses `BS == mx_block` (D/mx_block scales per row); PER-TOKEN uses
    # `BS == D` so the SINGLE per-(token, head) scale slot (`_SB == 1`)
    # dequantizes the whole head -- structurally identical to MXINT8 (one block
    # per token), so QK/PV read a fully-dequantized K/V with no per-key fold.
    comptime _needs_scale_ring = kv_is_mxint8 or kv_is_pertoken_int8
    # Widen block size: PER-TOKEN == whole head (one scale/token), else mx_block.
    comptime _MX_WIDEN_BS = D if kv_is_pertoken_int8 else mx_block
    # MXINT8 per-block-scale prefetch ring (P_STAGES deep, mirroring the K/V
    # byte ring): tile k's scales are prefetched during tile k-1 compute, so the
    # tile-top scale DMA -- previously an inline submit+wait that was 100%
    # exposed on the copy lane -- is now overlapped and the tile-top wait is a
    # no-op.  +128 B (one HVX vector) tail pad per stage: `_int8_to_f16_mxblock`
    # loads the row scales with `load[width=64]`, over-reading `(64 - _SB)` fp16
    # past the last row; the pad keeps the over-read inside this stage's mapped
    # VTCM independent of the neighbouring scratch bump order.
    var MXS_K_addr = Array[Int, P_STAGES](fill=Int(0))
    var MXS_V_addr = Array[Int, P_STAGES](fill=Int(0))
    comptime if _needs_scale_ring:
        for _s in range(P_STAGES):
            MXS_K_addr[_s] = Int(vtcm.alloc(BN * _SB * 2 + 128))
        for _s in range(P_STAGES):
            MXS_V_addr[_s] = Int(vtcm.alloc(BN * _SB * 2 + 128))
    # PER-HEAD / PER-CHANNEL int8 FROZEN deq table (this layer), resident.
    # Per-head: `2*Hkv` fp16 (a scalar per head).  Per-channel: `2*Hkv*D` fp16 (a
    # D-vector per head).  Allocated only on those paths; +128 B tail pad for DMA
    # slack.
    comptime _PHS_N = (2 * Hkv * D) if kv_is_perchan_int8 else (2 * Hkv)
    # Dummy unless per-head / per-channel (see below).
    var PHS_v = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    comptime if kv_is_perhead_int8 or kv_is_perchan_int8:
        PHS_v = vtcm.alloc(_PHS_N * 2 + 128)
    var phs_vtcm = PHS_v.unsafe_bitcast[Float16]()
    var Kf16_v = vtcm.alloc(BN * D * 2)
    var Vf16_v = vtcm.alloc(BN * D * 2)
    var S_v = vtcm.alloc(BN * 4)
    var PM_v = vtcm.alloc(MAX_HEADS_PER_GROUP * NHVX * 4)
    var PL_v = vtcm.alloc(MAX_HEADS_PER_GROUP * NHVX * 4)
    var PV_v = vtcm.alloc(MAX_HEADS_PER_GROUP * NHVX * D * 4)
    # Across-heads exchange region: `n_heads` slots of `[O: D fp32][m][l]`,
    # each padded to HMX_ALIGNMENT so a slot broadcast never touches its
    # neighbour, laid out `[OWN: n_heads][PEER: n_heads]` identically on every
    # core. One broadcast of the whole OWN block therefore lands in the peer's
    # PEER block, and the two partials for a head sit a COMPTIME
    # `XCH_HALF_F32` apart -- exactly the `PART_STRIDE` / `MS_STRIDE` view
    # `_dec_epilogue` already takes. Plus the per-NSP multicast dst-offset
    # table and the one offset scalar it points at.
    comptime XCH_SLOT_BYTES = (
        (D * 4 + 8 + HMX_ALIGNMENT - 1) // HMX_ALIGNMENT
    ) * HMX_ALIGNMENT
    comptime XCH_SLOT_F32 = XCH_SLOT_BYTES // 4
    comptime XCH_ROWS = group_size if engage_unit else n_heads
    comptime XCH_HALF_BYTES = XCH_ROWS * XCH_SLOT_BYTES
    comptime XCH_HALF_F32 = XCH_ROWS * XCH_SLOT_F32
    comptime PTR_BYTES = size_of[Pointer[UInt32, MutUnsafeAnyOrigin]]()
    var xch_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    var mc_off_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    var dstoff_raw = Pointer[UInt8, MutUnsafeAnyOrigin].unsafe_dangling()
    comptime if engage_slice:
        xch_raw = vtcm.alloc(2 * XCH_HALF_BYTES)
        mc_off_raw = vtcm.alloc[alignment=8](num_cores * PTR_BYTES)
        dstoff_raw = vtcm.alloc[alignment=8](4)

    # Contract gate for the `alignment=HVX_VECTOR_SIZE` load/stores below: an
    # unaligned HVX `vmem` does not fault, it silently reads the wrong data.
    # Every base here is an `HMX_ALIGNMENT` (2048) allocation and every
    # offset is a multiple of `D * size_of[elem]()` or `W_EXP * 4`, both
    # multiples of 128, so this holds by construction. Checked once per launch,
    # outside every loop.
    debug_assert(
        Int(Q_v_base) % HVX_VECTOR_SIZE == 0
        and Int(Kf16_v) % HVX_VECTOR_SIZE == 0
        and Int(Vf16_v) % HVX_VECTOR_SIZE == 0
        and Int(S_v) % HVX_VECTOR_SIZE == 0
        and Int(PV_v) % HVX_VECTOR_SIZE == 0,
        "fp8 decode VTCM bases must be HVX_VECTOR_SIZE-aligned",
    )
    for _s in range(P_STAGES):
        debug_assert(
            K_rm_addr[_s] % HVX_VECTOR_SIZE == 0
            and V_rm_addr[_s] % HVX_VECTOR_SIZE == 0,
            "fp8 decode K/V ring slots must be HVX_VECTOR_SIZE-aligned",
        )

    var q_offs = qoffs_raw.unsafe_bitcast[UInt32]()
    var c_lens = clens_raw.unsafe_bitcast[UInt32]()
    var lut_vtcm = lut_raw.unsafe_bitcast[UInt32]()
    var scale_lut_vtcm = lut_vtcm
    comptime if scales_lut:
        scale_lut_vtcm = lut_raw.unsafe_offset(_NUM_LUT_BYTES).unsafe_bitcast[
            UInt32
        ]()
    var Qp_base = Q_v_base.unsafe_bitcast[Float16]()
    var sp = S_v.unsafe_bitcast[Float32]()
    var pm_p = PM_v.unsafe_bitcast[Float32]()
    var pl_p = PL_v.unsafe_bitcast[Float32]()
    var pv_p = PV_v.unsafe_bitcast[Float32]()
    var deq_vtcm = DEQ_v.unsafe_bitcast[Float16]()
    var kf16 = Kf16_v.unsafe_bitcast[Float16]()
    var vf16 = Vf16_v.unsafe_bitcast[Float16]()
    # Fold the int8-KV K-block dequant scale into the softmax scale (no-op for
    # E4M3UZ / fp16 where qk_scale == 1.0).
    var sf32 = Float32(scale) * qk_scale

    # ---- Across-heads exchange wiring. ----
    var xch_f32 = xch_raw.unsafe_bitcast[Float32]()
    var mc_offsets = mc_off_raw.unsafe_bitcast[
        Pointer[UInt32, MutUnsafeAnyOrigin]
    ]()
    var dstoff_p = dstoff_raw.unsafe_bitcast[UInt32]()
    comptime if engage_slice:
        comptime assert (D * 4) % HVX_VECTOR_SIZE == 0, (
            "across-heads exchange: head_dim * size_of[Float32]() must be a"
            " multiple of HVX_VECTOR_SIZE"
        )
        # One offset scalar for the whole launch: every tree edge broadcasts
        # the sender's OWN block into the receiver's PEER block, and the two
        # blocks sit at the same offsets on every core.
        if is_dma:
            dstoff_p[] = UInt32(Int(xch_raw) + XCH_HALF_BYTES - vtcm_origin)
        debug_assert(
            Int(xch_f32) % HVX_VECTOR_SIZE == 0,
            "across-heads exchange base must be HVX_VECTOR_SIZE-aligned",
        )

    # ---- Metadata DMA (q_offsets, cache_lengths, kv_lookup_table) +
    # E4M3UZ dequant LUT. ----
    if is_dma:
        _dec_meta_dma[sparse=selected_block_count > 0](
            thread_id,
            q_offsets,
            cache_lengths,
            kv_lookup_table,
            qoffs_raw,
            clens_raw,
            lut_raw,
            batch_size,
            max_pages_per_seq,
        )
        comptime if scales_lut:
            # The region form splits the copy when the row width overflows a
            # native 2-D descriptor's 16-bit width field.
            var hslut = DMAOps.submit_2d_region(
                thread_id,
                selected_blocks.unsafe_bitcast[UInt8](),
                scale_lut_vtcm.unsafe_bitcast[UInt8](),
                UInt32(batch_size),
                UInt32(max_pages_per_seq * 4),
                UInt32(max_pages_per_seq * 4),
                UInt32(max_pages_per_seq * 4),
                True,
                False,
                0,
            )
            _ = qshim_udma_wait(hslut)
        # The E4M3UZ dequant LUT is only read by the fp8 vlut upcast path; the
        # int8 widen paths never touch it, so skip its DMA (they pass a
        # dangling `deq_table`).
        comptime if (
            not kv_is_int8
            and not kv_is_mxint8
            and not kv_is_perhead_int8
            and not kv_is_perchan_int8
            and not kv_is_pertoken_int8
        ):
            var htbl = DMAOps.submit_linear(
                thread_id,
                deq_table.unsafe_bitcast[UInt8](),
                UInt32(DEQ_TABLE_HWORDS * 2),
                DEQ_v,
                True,
                0,
            )
            _ = qshim_udma_wait(htbl)
        # PER-HEAD / PER-CHANNEL int8: DMA this layer's FROZEN deq table resident
        # to VTCM (`_PHS_N` fp16 = 2*Hkv scalars for per-head, 2*Hkv*D for
        # per-channel; the same paged front of `perhead_scale`).
        comptime if kv_is_perhead_int8 or kv_is_perchan_int8:
            var hphs = DMAOps.submit_linear(
                thread_id,
                perhead_scale.unsafe_offset(
                    Int(layer_idx) * _PHS_N
                ).unsafe_bitcast[UInt8](),
                UInt32(_PHS_N * 2),
                PHS_v,
                True,
                0,
            )
            _ = qshim_udma_wait(hphs)
        # MXINT8 per-token scales are paged (like K/V), so they are DMA'd per
        # tile inside the tile loop, not once here.
    # Sparse: an HVX thread, idle until the barrier, fetches every row list
    # while the load thread runs the transfers above, so the lists add no wait.
    # The lists are walked in the order the indexer gives them: no sort.
    comptime if selected_block_count > 0:
        if is_hvx and tidx == 0:
            _ = qshim_udma_wait(
                _sparse_submit_row_lists[selected_block_count](
                    thread_id,
                    selected_blocks,
                    sparse_raw.unsafe_bitcast[UInt32](),
                    0,
                    n_kv_heads * (total_rows if total_rows > 0 else batch_size),
                )
            )
    sync_threads[Int(THREAD_MASK)](thread_id)
    # The lists were fetched for `total_rows` rows before the offsets arrived.
    comptime if selected_block_count > 0:
        if Int(q_offs.unsafe_offset(batch_size)[]) != (
            total_rows if total_rows > 0 else batch_size
        ):
            _launch_fatal[
                "sparse decode: total_rows differs from q_offsets[batch_size]\n"
            ]()
            return

    comptime if instrumented:
        if tidx == 0:
            ts_buf.unsafe_offset(
                core_id * TS_SLOTS_PER_CORE + 1
            )[] = read_cycle_counter()

    # Paged-block stride bookkeeping (rank-6
    # [num_blocks, 2, num_layers, page_size, Hkv, D]).
    comptime layer_stride_elems = page_size * Hkv * D
    var dim1_stride_elems = num_layers * layer_stride_elems
    var block_stride_elems = 2 * dim1_stride_elems
    # MXINT8 scale buffer strides: same rank-6 paged layout, head_dim -> D/mx_block.
    comptime scale_layer_stride = page_size * Hkv * _SB
    var scale_dim1_stride = num_layers * scale_layer_stride
    var scale_block_stride = 2 * scale_dim1_stride
    comptime scale_row_stride = Hkv * _SB

    # ---- Outer batch loop. Within each batch, walk this core's head
    # range grouping consecutive same-kv_h heads (same pattern as
    # fa_decode_hvx). ----
    # Unit slots, and a query row per item without them for a sparse launch:
    # see `fa_decode_hvx_ragged_paged`.
    # Dense decode keeps its own text: none of this is evaluated for it.
    # Dense decode keeps `b` the loop variable and these locals unread: none of
    # the row machinery below is evaluated for it.
    comptime row_walk = engage_unit or selected_block_count > 0 or crouton_io
    var unit_rows = 0
    var unit_slot = 0
    comptime if row_walk:
        unit_rows = Int(q_offs.unsafe_offset(batch_size)[])
    comptime if engage_unit:
        unit_slot = core_id >> SLICE_ROUNDS
    for b in range(
        _decode_item_count[
            engage_unit, selected_block_count > 0 or crouton_io, UNIT_SLOTS, Hkv
        ](batch_size, unit_rows)
    ):
        var unit_live = True
        var unit_t = 0
        var unit_kv = 0
        var row_request = 0
        comptime if row_walk:
            var row = b
            comptime if engage_unit:
                var unit = b * UNIT_SLOTS + unit_slot
                unit_live = unit < unit_rows * Hkv
                if not unit_live:
                    unit = 0
                row = unit // Hkv
                unit_kv = unit - row * Hkv
            row_request = _request_of_row(q_offs, row)
            unit_t = row - Int(q_offs.unsafe_offset(row_request)[])
        var q_seq_start = Int(
            q_offs.unsafe_offset(_item_request[row_walk](b, row_request))[]
        )
        var q_len_b = (
            Int(
                q_offs.unsafe_offset(
                    _item_request[row_walk](b, row_request) + 1
                )[]
            )
            - q_seq_start
        )
        comptime if row_walk:
            q_seq_start += unit_t
        comptime if not row_walk:
            if q_len_b != 1:
                continue
        var cache_len_b = Int(
            c_lens.unsafe_offset(_item_request[row_walk](b, row_request))[]
        )
        # See top-of-fn comment on _is_cache_length_accurate.
        var kv_len_b = cache_len_b
        comptime if row_walk:
            comptime if _is_cache_length_accurate:
                kv_len_b += unit_t - (q_len_b - 1)
            else:
                kv_len_b += unit_t + 1
        else:
            comptime if not _is_cache_length_accurate:
                kv_len_b += q_len_b
        var num_kv_tiles_b = ceildiv(kv_len_b, BN)
        var sparse_b = Pointer[UInt32, MutUnsafeAnyOrigin].unsafe_dangling()
        comptime if selected_block_count > 0:
            sparse_b = sparse_raw.unsafe_bitcast[UInt32]().unsafe_offset(
                (
                    (unit_kv if engage_unit else h_start // group_size)
                    * unit_rows
                    + q_seq_start
                )
                * SPARSE_STRIDE
            )
            num_kv_tiles_b = _sparse_live_block_count[selected_block_count](
                sparse_b, ceildiv(kv_len_b, BN)
            )

        # Sliding window: first tile holding a key inside the window. Below it
        # `_dec_mma_qk` masks every key to `-1.0e30`, and the first live tile's
        # `m` jump then clears the lazy gate, so its correction is
        # `exp_approx(-1.0e30 - m_new)` -- which `exp_approx_fp32` clamps to
        # exponent -127 and returns as EXACTLY 0.0, zeroing whatever those
        # tiles accumulated into `l` and `PV`. So they are not merely masked,
        # they are multiplied out, and bounding the walk here is bit-exact
        # while also removing their DMA and, on the quantised path, their
        # widen.
        var first_tile = 0
        comptime if (
            sliding_window_tile_bound
            and local_window > 0
            and selected_block_count == 0
        ):
            var first_live_key = kv_len_b - local_window
            if first_live_key > 0:
                # Tile `t` is entirely masked iff its last key is below the
                # window: `(t + 1) * BN <= first_live_key`.
                first_tile = first_live_key // BN
        var live_tiles = num_kv_tiles_b - first_tile

        # This core's slice of the live tile range. Split by TILE, not by key:
        # no tile is shared, so the page walk, the prefetch ring and the tail
        # path are untouched, and the ragged last tile sits inside exactly one
        # core's slice. A core whose slice is empty keeps the state
        # `_dec_init_state` wrote, which is the identity partial the merge
        # already knows how to absorb.
        var tile_base = first_tile
        var tile_count = live_tiles
        # Runtime, because `kv_len_b` is: a mixed batch can be worth slicing
        # for one sequence and not the next. Every core derives it from the
        # same `live_tiles`, so they always agree.
        var slice_active = live_tiles >= SLICE_MIN_TILES
        comptime if engage_unit:
            slice_active = True
        var hb_start = h_start
        var hb_end = h_end
        comptime if engage_unit:
            hb_start = unit_kv * group_size
            hb_end = hb_start + group_size
        comptime if engage_slice:
            if slice_active:
                # `ceildiv` puts the remainder on the low cores; the tail cores
                # can then run past the end, which the clamp turns into an
                # empty slice.
                var slice_tiles = ceildiv(live_tiles, SLICE_CORES)
                tile_base = (
                    first_tile
                    + _key_group[engage_unit, SLICE_CORES](core_id)
                    * slice_tiles
                )
                if tile_base > num_kv_tiles_b:
                    tile_base = num_kv_tiles_b
                tile_count = num_kv_tiles_b - tile_base
                if tile_count > slice_tiles:
                    tile_count = slice_tiles
                comptime if engage_unit:
                    if not unit_live:
                        tile_count = 0
            else:
                # Too short to be worth a `num_cores`-way reduce: fall back to
                # the historical partition for this batch -- core `h` owns head
                # `h` and walks the live range, the rest stand down.
                if core_id < n_heads:
                    hb_start = core_id
                    hb_end = core_id + 1
                else:
                    hb_start = 0
                    hb_end = 0

        var hg = hb_start
        while hg < hb_end:
            var kv_h_g = hg // group_size
            var group_first = hg
            while hg < hb_end and (hg // group_size) == kv_h_g:
                hg += 1
            var group_count = hg - group_first
            # Sparse: this group's KV head has its own list, and so its own
            # tile count unless a cross-core split fixed the walk above.
            comptime if selected_block_count > 0:
                sparse_b = sparse_raw.unsafe_bitcast[UInt32]().unsafe_offset(
                    (kv_h_g * unit_rows + q_seq_start) * SPARSE_STRIDE
                )
                if not _sparse_ids_in_sequence[selected_block_count](
                    sparse_b,
                    ceildiv(
                        cache_len_b
                        + (0 if _is_cache_length_accurate else q_len_b),
                        BN,
                    ),
                ):
                    _launch_fatal[
                        "sparse decode: a selected block id is past the"
                        " sequence (HVX quantised)\n"
                    ]()
                    return
                comptime if not engage_slice:
                    tile_count = _sparse_live_block_count[selected_block_count](
                        sparse_b, ceildiv(kv_len_b, BN)
                    )

            # PER-HEAD int8: fold this kv-head's deqs into the softmax scale (K)
            # and output scale (V), exactly the per-tensor fold indexed by
            # kv_h_g.  One VTCM scalar read per head-group; zero per-element.
            # Non-perhead paths keep the hoisted sf32/out_scale unchanged.
            var sf32_h = sf32
            var out_scale_h = out_scale
            comptime if kv_is_perhead_int8:
                sf32_h = sf32 * Float32(phs_vtcm.unsafe_offset(kv_h_g)[])
                out_scale_h = Float32(phs_vtcm.unsafe_offset(Hkv + kv_h_g)[])

            var k_layer_base = kv_blocks.unsafe_offset(
                Int(layer_idx) * layer_stride_elems
            ).unsafe_offset(kv_h_g * D)
            var v_layer_base = (
                kv_blocks.unsafe_offset(dim1_stride_elems)
                .unsafe_offset(Int(layer_idx) * layer_stride_elems)
                .unsafe_offset(kv_h_g * D)
            )
            var paged_meta = PagedTileMeta(
                lut_vtcm,
                max_pages_per_seq,
                page_size,
                block_stride_elems,
                kv_row_stride_elems,
                _item_request[row_walk](b, row_request),
            )
            # MXINT8 per-token scale bases + paged meta (scale lut and strides).
            var scale_k_base = mx_scale.unsafe_offset(
                Int(layer_idx) * scale_layer_stride
            ).unsafe_offset(kv_h_g * _SB)
            var scale_v_base = (
                mx_scale.unsafe_offset(scale_dim1_stride)
                .unsafe_offset(Int(layer_idx) * scale_layer_stride)
                .unsafe_offset(kv_h_g * _SB)
            )
            var scale_paged_meta = PagedTileMeta(
                scale_lut_vtcm,
                max_pages_per_seq,
                page_size,
                scale_block_stride,
                scale_row_stride,
                _item_request[row_walk](b, row_request),
            )

            # ---- DMA Q for all heads in the group + init K/V prefetch
            # ring (page-walked). ----
            var K_handles = Array[UInt32, P_STAGES](fill=UInt32(0))
            var V_handles = Array[UInt32, P_STAGES](fill=UInt32(0))
            var MXS_K_handles = Array[UInt32, P_STAGES](fill=UInt32(0))
            var MXS_V_handles = Array[UInt32, P_STAGES](fill=UInt32(0))
            comptime if crouton_io:
                if is_hvx and tidx < NHVX:
                    _dec_crouton_q[D=D, NHVX=NHVX](
                        q,
                        Q_v_base,
                        q_seq_start,
                        group_first,
                        group_count,
                        n_heads * D,
                        tidx,
                    )
            if is_dma:
                _dec_prologue_dma[
                    crouton_io=crouton_io,
                    PRIME=P_STAGES - 1,
                    D=D,
                    DT=DT,
                    DT_KV=DT_KV,
                    q_row_stride_elems=q_row_stride_elems,
                    kv_row_stride_elems=kv_row_stride_elems,
                    BN=BN,
                    selected_block_count=selected_block_count,
                ](
                    thread_id,
                    q,
                    k_layer_base,
                    v_layer_base,
                    Q_v_base,
                    K_rm_addr,
                    V_rm_addr,
                    K_handles,
                    V_handles,
                    paged_meta,
                    group_count,
                    group_first,
                    q_seq_start,
                    kv_len_b,
                    tile_base,
                    tile_count,
                    sparse_b,
                )
                comptime if _needs_scale_ring:
                    _dec_scale_prime[
                        PRIME=P_STAGES - 1,
                        SB=_SB,
                        scale_row_stride=scale_row_stride,
                        BN=BN,
                        selected_block_count=selected_block_count,
                    ](
                        thread_id,
                        scale_k_base,
                        scale_v_base,
                        MXS_K_addr,
                        MXS_V_addr,
                        MXS_K_handles,
                        MXS_V_handles,
                        scale_paged_meta,
                        kv_len_b,
                        tile_base,
                        tile_count,
                        sparse_b,
                    )
            sync_threads[Int(THREAD_MASK)](thread_id)

            # ---- Init per-head running state (m=-inf, l=0, PV=0). ----
            if is_hvx and tidx < NHVX:
                _dec_init_state[D=D, D_VEC=D_VEC, NHVX=NHVX](
                    group_count, tidx, pm_p, pl_p, pv_p
                )
            sync_threads[Int(THREAD_MASK)](thread_id)

            # ---- Tile loop. K/V loaded ONCE per (b, kv_h, kvi); used
            # by all group_count heads on this core. ----
            for jt in range(tile_count):
                # `jt` counts this core's tile range so the ring slot and the
                # prefetch distance stay relative to it; the absolute tile is
                # `tile_base + jt`. It doubles as the profiling slot index, so
                # a bounded or sliced walk still lands in the first
                # `MAX_PROFILED_TILES` slots.
                var kvi = tile_base + jt
                var kv_tile_start = _kv_tile_start[selected_block_count, BN](
                    kvi, sparse_b
                )
                var kv_rows = BN
                if kv_tile_start + kv_rows > kv_len_b:
                    kv_rows = kv_len_b - kv_tile_start
                    # An unselected slot has no rows at all.
                    comptime if selected_block_count > 0:
                        if kv_rows < 0:
                            kv_rows = 0
                var stage = jt % P_STAGES

                comptime if instrumented:
                    if tidx == 0 and b == 0 and jt < MAX_PROFILED_TILES:
                        tile_ts_buf.unsafe_offset(
                            core_id * TILE_TS_SLOTS_PER_CORE_QUANT + jt * 7 + 0
                        )[] = read_cycle_counter()

                if is_dma:
                    _dec_load[selected_block_count=selected_block_count](
                        thread_id, K_handles, V_handles, stage, kv_rows
                    )
                    # MXINT8: wait this tile's per-block K/V scales, submitted
                    # `P_STAGES - 1` tiles ago by `_dec_scale_prefetch_next`, so
                    # this wait is a no-op rather than the old inline
                    # submit+wait that sat 100% exposed on the copy lane.
                    comptime if _needs_scale_ring:
                        if kv_rows > 0:
                            _ = qshim_udma_wait(MXS_K_handles[stage])
                            _ = qshim_udma_wait(MXS_V_handles[stage])
                sync_threads[Int(THREAD_MASK)](thread_id)

                comptime if instrumented:
                    if tidx == 0 and b == 0 and jt < MAX_PROFILED_TILES:
                        tile_ts_buf.unsafe_offset(
                            core_id * TILE_TS_SLOTS_PER_CORE_QUANT + jt * 7 + 1
                        )[] = read_cycle_counter()

                # Submit tile `jt + P_STAGES - 1`'s K/V (+ per-block scale) DMA
                # here, immediately after the DMA barrier, so the submit cost
                # of each of these 2 (MXINT8: 4) descriptors overlaps HVX
                # compute rather than the window where the whole team waits on
                # the load thread. The destination slot is the one tile
                # `jt - 1` finished with, released by its post-compute barrier
                # -- see `_dec_prefetch_next`.
                if is_dma:
                    _dec_prefetch_next[
                        DIST=P_STAGES - 1,
                        D=D,
                        DT_KV=DT_KV,
                        kv_row_stride_elems=kv_row_stride_elems,
                        BN=BN,
                        selected_block_count=selected_block_count,
                    ](
                        thread_id,
                        k_layer_base,
                        v_layer_base,
                        K_rm_addr,
                        V_rm_addr,
                        K_handles,
                        V_handles,
                        paged_meta,
                        jt,
                        kv_len_b,
                        tile_base,
                        tile_count,
                        sparse_b,
                    )
                    comptime if _needs_scale_ring:
                        _dec_scale_prefetch_next[
                            DIST=P_STAGES - 1,
                            SB=_SB,
                            scale_row_stride=scale_row_stride,
                            BN=BN,
                            selected_block_count=selected_block_count,
                        ](
                            thread_id,
                            scale_k_base,
                            scale_v_base,
                            MXS_K_addr,
                            MXS_V_addr,
                            MXS_K_handles,
                            MXS_V_handles,
                            scale_paged_meta,
                            jt,
                            kv_len_b,
                            tile_base,
                            tile_count,
                            sparse_b,
                        )

                var kp_fp8 = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=K_rm_addr[stage]
                )
                var vp_fp8 = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=V_rm_addr[stage]
                )

                # ---- Per-tile vlut upcast: fp8 K/V ring tile -> f16 scratch,
                # on the HVX permute/shift unit.  Each HVX thread converts
                # exactly its own key-slice [key_begin, key_end) (the slice it later reads in
                # QK/PV), so no post-convert barrier is needed.  Done once per
                # tile and reused by all `group_count` heads. ----
                if is_hvx and tidx < NHVX:
                    var conv_keys_per_thread = ceildiv(kv_rows, NHVX)
                    var conv_key_begin = tidx * conv_keys_per_thread
                    var conv_key_end = min(
                        conv_key_begin + conv_keys_per_thread, kv_rows
                    )
                    if conv_key_end > conv_key_begin:
                        var nb = (conv_key_end - conv_key_begin) * D
                        comptime if kv_is_mxint8 or kv_is_pertoken_int8:
                            # Per-(token, block) scales for this tile live in ring
                            # slot `stage`; rows [conv_key_begin, conv_key_end) index at conv_key_begin (stride
                            # _SB). The runtime-indexed ring-slot address is read
                            # ONCE per tile here (dead before the group loop) --
                            # the VTCM-spill-safe pattern under TP.
                            var mxs_k_vtcm = Pointer[
                                Float16, MutUnsafeAnyOrigin
                            ](unsafe_from_address=MXS_K_addr[stage])
                            var mxs_v_vtcm = Pointer[
                                Float16, MutUnsafeAnyOrigin
                            ](unsafe_from_address=MXS_V_addr[stage])
                            _int8_to_f16_mxblock[
                                D=D,
                                BS=_MX_WIDEN_BS,
                                scale_group=mx_scale_group,
                            ](
                                kf16.unsafe_offset(conv_key_begin * D),
                                kp_fp8.unsafe_offset(conv_key_begin * D),
                                mxs_k_vtcm.unsafe_offset(conv_key_begin * _SB),
                                conv_key_end - conv_key_begin,
                            )
                            _int8_to_f16_mxblock[
                                D=D,
                                BS=_MX_WIDEN_BS,
                                scale_group=mx_scale_group,
                            ](
                                vf16.unsafe_offset(conv_key_begin * D),
                                vp_fp8.unsafe_offset(conv_key_begin * D),
                                mxs_v_vtcm.unsafe_offset(conv_key_begin * _SB),
                                conv_key_end - conv_key_begin,
                            )
                        elif kv_is_perchan_int8:
                            # PER-CHANNEL: native widen then multiply by this
                            # kv-head's FROZEN per-channel deq D-vector (resident
                            # in `phs_vtcm`; K at [layer, 0, kv_h_g, :], V at
                            # [layer, 1, kv_h_g, :]).  Applied in the widen (no
                            # fold into sf32/out_scale, which cannot carry a
                            # per-channel scale); QK/PV then read a fully
                            # dequantized K/V.
                            _int8_to_f16_perchan[D=D](
                                kf16.unsafe_offset(conv_key_begin * D),
                                kp_fp8.unsafe_offset(conv_key_begin * D),
                                phs_vtcm.unsafe_offset(kv_h_g * D),
                                nb,
                            )
                            _int8_to_f16_perchan[D=D](
                                vf16.unsafe_offset(conv_key_begin * D),
                                vp_fp8.unsafe_offset(conv_key_begin * D),
                                phs_vtcm.unsafe_offset(Hkv * D).unsafe_offset(
                                    kv_h_g * D
                                ),
                                nb,
                            )
                        elif kv_is_int8 or kv_is_perhead_int8:
                            # PER-TENSOR / PER-HEAD reuse the scale-free native
                            # widen; the per-tensor / per-head deq folds into
                            # sf32/out_scale, so no scale is applied here.
                            _int8_to_f16_native(
                                kf16.unsafe_offset(conv_key_begin * D),
                                kp_fp8.unsafe_offset(conv_key_begin * D),
                                nb,
                            )
                            _int8_to_f16_native(
                                vf16.unsafe_offset(conv_key_begin * D),
                                vp_fp8.unsafe_offset(conv_key_begin * D),
                                nb,
                            )
                        else:
                            _e4m3uz_to_f16_vlut(
                                kf16.unsafe_offset(conv_key_begin * D),
                                kp_fp8.unsafe_offset(conv_key_begin * D),
                                deq_vtcm,
                                nb,
                            )
                            _e4m3uz_to_f16_vlut(
                                vf16.unsafe_offset(conv_key_begin * D),
                                vp_fp8.unsafe_offset(conv_key_begin * D),
                                deq_vtcm,
                                nb,
                            )

                comptime if instrumented:
                    if tidx == 0 and b == 0 and jt < MAX_PROFILED_TILES:
                        tile_ts_buf.unsafe_offset(
                            core_id * TILE_TS_SLOTS_PER_CORE_QUANT + jt * 7 + 2
                        )[] = read_cycle_counter()

                var kp_tile = kf16
                var vp_tile = vf16

                for gi in range(group_count):
                    var qpg = Qp_base.unsafe_offset(gi * D)

                    var m_new: Float32 = Float32(0)
                    var m_old: Float32 = Float32(0)
                    if is_hvx and tidx < NHVX:
                        _dec_mma_qk[
                            D=D,
                            D_VEC=D_VEC,
                            NHVX=NHVX,
                            local_window=local_window,
                            packed_qk=packed_qk,
                        ](
                            kp_tile,
                            qpg,
                            sp,
                            kv_rows,
                            kv_len_b,
                            kv_tile_start,
                            tidx,
                            sf32_h,
                            pm_p,
                            gi,
                            m_old,
                            m_new,
                        )

                    comptime if instrumented:
                        if (
                            tidx == 0
                            and b == 0
                            and gi == 0
                            and jt < MAX_PROFILED_TILES
                        ):
                            tile_ts_buf.unsafe_offset(
                                core_id * TILE_TS_SLOTS_PER_CORE_QUANT
                                + jt * 7
                                + 3
                            )[] = read_cycle_counter()

                    if is_hvx and tidx < NHVX:
                        # `hexagon_hvx` to avoid HVX instructions getting moved to other threads.
                        @__llvm_metadata(`llvm.hexagon_hvx`)
                        @__allow_legacy_any_origin_fields
                        def _wrap() {mut m_new, imm}:
                            # `instrumented` only: the two interleaved stamps
                            # below must stay between the stage calls.
                            var keys_per_thread = ceildiv(kv_rows, NHVX)
                            var key_begin = tidx * keys_per_thread
                            var key_end = key_begin + keys_per_thread
                            if key_end > kv_rows:
                                key_end = kv_rows
                            var l_new: Float32 = Float32(0)
                            var po: Array[SIMD[.float32, 64], D_VEC]
                            comptime if po_seed_variant >= 2:
                                po = Array[SIMD[.float32, 64], D_VEC](
                                    uninitialized=True
                                )
                            else:
                                po = Array[SIMD[.float32, 64], D_VEC](
                                    fill=SIMD[.float32, 64](0)
                                )
                            # PER-TOKEN: K already dequantized in the widen (BS == D),
                            # so no post-QK fold -- same as MXINT8.
                            # Lazy rescale: see fa_decode_hvx.mojo for the
                            # rationale. Same gate, same over-scale cancellation.
                            var correction = _dec_correction[
                                D=D,
                                D_VEC=D_VEC,
                                NHVX=NHVX,
                                lazy_rescale_threshold=lazy_rescale_threshold,
                                seed_po=po_seed_variant != 3,
                                seed_unroll=po_seed_variant == 1,
                            ](pv_p, pl_p, gi, tidx, m_old, m_new, l_new, po)
                            comptime if instrumented:
                                if (
                                    tidx == 0
                                    and b == 0
                                    and gi == 0
                                    and jt < MAX_PROFILED_TILES
                                ):
                                    tile_ts_buf.unsafe_offset(
                                        core_id * TILE_TS_SLOTS_PER_CORE_QUANT
                                        + jt * 7
                                        + 4
                                    )[] = read_cycle_counter()
                            _dec_softmax[pv_fmac=pv_fmac](
                                sp, key_begin, key_end, m_new, l_new
                            )
                            comptime if instrumented:
                                if (
                                    tidx == 0
                                    and b == 0
                                    and gi == 0
                                    and jt < MAX_PROFILED_TILES
                                ):
                                    tile_ts_buf.unsafe_offset(
                                        core_id * TILE_TS_SLOTS_PER_CORE_QUANT
                                        + jt * 7
                                        + 5
                                    )[] = read_cycle_counter()
                            # PER-TOKEN: V already dequantized in the widen, so no
                            # pre-PV fold; l_new stays summed from unscaled probs.
                            _dec_mma_pv[
                                D=D,
                                D_VEC=D_VEC,
                                NHVX=NHVX,
                                pv_fmac=pv_fmac,
                                seed_po=po_seed_variant == 3,
                            ](
                                vp_tile,
                                sp,
                                key_begin,
                                key_end,
                                po,
                                pm_p,
                                pl_p,
                                pv_p,
                                gi,
                                tidx,
                                m_new,
                                l_new,
                                correction,
                            )

                        _wrap()

                    comptime if instrumented:
                        if (
                            tidx == 0
                            and b == 0
                            and gi == 0
                            and jt < MAX_PROFILED_TILES
                        ):
                            tile_ts_buf.unsafe_offset(
                                core_id * TILE_TS_SLOTS_PER_CORE_QUANT
                                + jt * 7
                                + 6
                            )[] = read_cycle_counter()

                sync_threads[Int(THREAD_MASK)](thread_id)

            # ---- Final reduce + write output for each head in group. ----
            var out_row_ddr = output.unsafe_offset(
                (0 if crouton_io else q_seq_start * o_row_stride_elems)
            )
            comptime if engage_slice:
                if not slice_active:
                    # Fallback partition for this batch: this core owns one
                    # head and walked the whole live range, so this is the
                    # unsliced epilogue.
                    if is_hvx and tidx < NHVX:
                        for gi in range(group_count):
                            _dec_store_reduced[
                                crouton_io=crouton_io,
                                D=D,
                                D_VEC=D_VEC,
                                NHVX=NHVX,
                                NPART=NHVX,
                                PART_STRIDE=D,
                                MS_STRIDE=1,
                                pv_fmac=pv_fmac,
                                use_out_scale=True,
                            ](
                                pm_p,
                                pl_p,
                                pv_p,
                                out_row_ddr.unsafe_offset(
                                    (group_first + gi)
                                    * D
                                    * (BATCH_CROUTON_ROWS if crouton_io else 1)
                                ),
                                gi,
                                tidx,
                                out_scale_h,
                                crouton_row=q_seq_start,
                                crouton_cols=n_heads * D,
                            )
                else:
                    # ---- N-way reduce over the cores, once per batch. ----
                    # Every core holds a partial for EVERY head (it swept a
                    # distinct kv slice), so one pass moves all heads at once.
                    # Binary tree, `_DEC_TREE_ROUNDS` rounds: at round `r` the
                    # core whose bit `r` is clear sends its whole OWN block to
                    # the core whose bit `r` is set, which merges it in.
                    # Senders always have the LOWER index, the broadcast
                    # direction `test_multicast_parallel_groups` exercises, and
                    # the root is core `num_cores - 1`. One syncpoint per EDGE
                    # (`num_cores - 1` of them) so none is ever reused and no
                    # two live transfers ever share one -- which is why no ack
                    # is needed: a sender leaves the tree after sending.
                    if is_hvx and tidx < NHVX:
                        for hh in range(group_count):
                            var own = xch_f32.unsafe_offset(hh * XCH_SLOT_F32)
                            _dec_merge_to_partial[D=D, D_VEC=D_VEC, NHVX=NHVX](
                                pm_p,
                                pl_p,
                                pv_p,
                                own,
                                own.unsafe_offset(D),
                                own.unsafe_offset(D).unsafe_offset(1),
                                hh,
                                tidx,
                            )
                    sync_threads[Int(THREAD_MASK)](thread_id)

                    for r in range(SLICE_ROUNDS):
                        var bit = 1 << r
                        var lowmask = bit - 1
                        var in_tree = (
                            _key_group[engage_unit, SLICE_CORES](core_id)
                            & lowmask
                        ) == lowmask
                        var is_recv = (
                            in_tree
                            and (
                                _key_group[engage_unit, SLICE_CORES](core_id)
                                & bit
                            )
                            != 0
                        )
                        var sp_edge = UInt32(
                            SLICE_CORES
                            - (SLICE_CORES >> r)
                            + (
                                _key_group[engage_unit, SLICE_CORES](core_id)
                                >> (r + 1)
                            )
                        )
                        comptime if UNIT_SLOTS > 1:
                            sp_edge = UInt32(
                                UNIT_SLOTS * (SLICE_CORES - (SLICE_CORES >> r))
                                + unit_slot * (SLICE_CORES >> (r + 1))
                                + (
                                    _key_group[engage_unit, SLICE_CORES](
                                        core_id
                                    )
                                    >> (r + 1)
                                )
                            )
                        if is_dma:
                            if in_tree and not is_recv:
                                var dest = core_id | bit
                                mc_offsets.unsafe_offset(dest)[] = dstoff_p
                                _ = qshim_multicast_xfer(
                                    thread_id,
                                    xch_raw,
                                    mc_offsets,
                                    UInt32(1) << UInt32(dest),
                                    sp_edge,
                                    UInt32(XCH_HALF_BYTES),
                                )
                            elif is_recv:
                                _ = qshim_wait_on_multicast(sp_edge)
                        sync_threads[Int(THREAD_MASK)](thread_id)
                        if is_recv and is_hvx and tidx < NHVX:
                            # One tree step. Partial 0 is this core's own
                            # `(O, m, l)`, partial 1 the peer's at
                            # `+ XCH_HALF_F32`, and the rescaled sum lands back
                            # on partial 0 -- still a partial, so the next
                            # round can reduce it again. Each thread reads and
                            # writes only its own dim-chunks, so in place is
                            # race-free.
                            # `hexagon_hvx` to avoid HVX instructions getting moved to other threads.
                            @__llvm_metadata(`llvm.hexagon_hvx`)
                            @__allow_legacy_any_origin_fields
                            def _wrap_tree() {imm}:
                                for hh in range(group_count):
                                    var own = xch_f32.unsafe_offset(
                                        hh * XCH_SLOT_F32
                                    )
                                    var Mt = Float32(0)
                                    var Lt = Float32(0)
                                    var wt = Array[Float32, 2](fill=Float32(0))
                                    _dec_partial_weights[
                                        NPART=2, MS_STRIDE=XCH_HALF_F32
                                    ](
                                        own.unsafe_offset(D),
                                        own.unsafe_offset(D).unsafe_offset(1),
                                        0,
                                        Mt,
                                        Lt,
                                        wt,
                                    )
                                    for vi in range(tidx, D_VEC, NHVX):
                                        own.unsafe_store[
                                            width=64,
                                            alignment=HVX_VECTOR_SIZE,
                                        ](
                                            vi * 64,
                                            _dec_accum_chunk[
                                                NPART=2,
                                                PART_STRIDE=XCH_HALF_F32,
                                            ](own, 0, vi, wt),
                                        )

                            _wrap_tree()
                        sync_threads[Int(THREAD_MASK)](thread_id)
                        if is_recv and is_hvx and tidx == 0:
                            # `m` / `l` are still the SOURCES every thread read
                            # to build its weights, so they can only be
                            # committed once all of them are past the barrier
                            # above. Scalar only, no vector work.
                            for hh in range(group_count):
                                var own = xch_f32.unsafe_offset(
                                    hh * XCH_SLOT_F32
                                )
                                var Mc = Float32(0)
                                var Lc = Float32(0)
                                var wc = Array[Float32, 2](fill=Float32(0))
                                _dec_partial_weights[
                                    NPART=2, MS_STRIDE=XCH_HALF_F32
                                ](
                                    own.unsafe_offset(D),
                                    own.unsafe_offset(D).unsafe_offset(1),
                                    0,
                                    Mc,
                                    Lc,
                                    wc,
                                )
                                own.unsafe_offset(D)[] = Mc
                                own.unsafe_offset(D + 1)[] = Lc
                        # Cross-core boundary between rounds. Every core takes
                        # part, including the ones that already left the tree,
                        # so the PEER block is provably free before the next
                        # round writes it -- which is what lets one PEER block
                        # serve every round. Driven from the load thread, so no
                        # HVX thread ever blocks on a cross-core event.
                        sync_threads[Int(THREAD_MASK)](thread_id)
                        if is_dma:
                            _ = qshim_sync_nsps(UInt32((1 << num_cores) - 1))
                        sync_threads[Int(THREAD_MASK)](thread_id)

                    if (
                        _is_tree_root[engage_unit, SLICE_CORES, num_cores](
                            core_id, unit_live
                        )
                        and is_hvx
                        and tidx < NHVX
                    ):
                        for hh in range(group_count):
                            var own = xch_f32.unsafe_offset(hh * XCH_SLOT_F32)
                            _dec_store_reduced[
                                crouton_io=crouton_io,
                                D=D,
                                D_VEC=D_VEC,
                                NHVX=NHVX,
                                NPART=1,
                                PART_STRIDE=XCH_HALF_F32,
                                MS_STRIDE=XCH_HALF_F32,
                                pv_fmac=pv_fmac,
                                use_out_scale=True,
                            ](
                                own.unsafe_offset(D),
                                own.unsafe_offset(D).unsafe_offset(1),
                                own,
                                out_row_ddr.unsafe_offset(
                                    (group_first + hh)
                                    * D
                                    * (BATCH_CROUTON_ROWS if crouton_io else 1)
                                ),
                                0,
                                tidx,
                                out_scale_h,
                                crouton_row=q_seq_start,
                                crouton_cols=n_heads * D,
                            )
            else:
                for gi in range(group_count):
                    var h = group_first + gi
                    var out_head_ddr = out_row_ddr.unsafe_offset(
                        h * D * (BATCH_CROUTON_ROWS if crouton_io else 1)
                    )
                    if is_hvx and tidx < NHVX:
                        _dec_epilogue[
                            crouton_io=crouton_io,
                            D=D,
                            D_VEC=D_VEC,
                            NHVX=NHVX,
                            pv_fmac=pv_fmac,
                            use_out_scale=True,
                        ](
                            pm_p,
                            pl_p,
                            pv_p,
                            out_head_ddr,
                            gi,
                            tidx,
                            out_scale_h,
                            crouton_row=q_seq_start,
                            crouton_cols=n_heads * D,
                        )
            sync_threads[Int(THREAD_MASK)](thread_id)

        comptime if instrumented:
            if tidx == 0 and b < 4:
                ts_buf.unsafe_offset(
                    core_id * TS_SLOTS_PER_CORE + 2 + b
                )[] = read_cycle_counter()

    comptime if instrumented:
        if tidx == 0:
            ts_buf.unsafe_offset(
                core_id * TS_SLOTS_PER_CORE + 6
            )[] = read_cycle_counter()
