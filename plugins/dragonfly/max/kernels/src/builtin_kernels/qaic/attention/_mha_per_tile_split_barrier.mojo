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

"""Split-barrier per-(head, q-tile) FlashAttention body for QA100.

Single-code-path fork of `_mha_per_tile.mojo` for the pipe-driven split-barrier
tile callers in `mha_ragged_paged.mojo` (`use_split_barrier=True`,
`kv_pre_converted=False`). The legacy `_mha_per_tile.mojo` keeps the
team-barrier bulk path (`kv_pre_converted=True`) and the `mha.mojo` callers;
this file bakes `use_split_barrier=True` / `kv_pre_converted=False` into one
path so future warp-specialization work can diverge without touching those
callers. No behavior change vs the split-barrier instantiation of
`_mha_per_tile._fa_per_tile_body` (NFC).

Shared work-distribution types / helpers / ring-stage constants
(`FAPerQContext`, `PagedTileMeta`, `_kv_dma_src`, `BM`, ...) are
imported from `_mha_per_tile` so the two files stay type-compatible across the
`mha_ragged_paged` call boundary.
"""
from qaic_max.hmx import (
    HMXMatmulDims,
    QAicHMXDims,
    hmx_crouton_matmul_16b,
)
from ..tile.hmx_crouton import (
    hmx_cm_matmul_rhs_to_crouton_16b,
    hmx_rm_matmul_rhs_to_crouton_16b,
)
from qaic_max.qshim import (
    LOG_MASK_FATAL,
    qshim_log,
    qshim_udma_wait,
)
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    dma_thread_id,
    hmx_thread_id,
    num_hvx_threads as target_num_hvx_threads,
)
from std.math import ceildiv, iota as std_iota
from std.memory import bitcast
from std.sys import size_of, masked_store
from ._kv_crouton import (
    _cm_f16_to_crouton as _cm_f16_to_crouton_impl,
    _q_rm_to_crouton as _q_rm_to_crouton_impl,
    _rm_f16_to_crouton as _rm_f16_to_crouton_impl,
)
from std.sys.defines import get_defined_bool
from std.sys.intrinsics import llvm_intrinsic

from .online_softmax import (
    FA_O_ACC_DTYPE,
    FA_STATE_DTYPE,
    FAOnlineSoftmax,
    _crouton_pair_offset,
    _hp_first_owned_pair,
    _o_acc_add_pv,
    _o_acc_one,
    _o_acc_row_offset,
    _o_acc_scale_rows,
    _o_acc_update_two_tiles,
    sink_denominator_term,
)
from ..pipeline import (
    QaicPipelineConsumer,
    QaicPipelineProducer,
    _QAicCounter,
)
from qaic_max.sync import (
    qaic_sync_threads,
    sync_threads,
)
from ..softmax.only_softmax import OnlineState
from ..sparse_gather import GatherSource, gather_rows
from ..utils import read_cycle_counter
from qaic_max.dma import DMAOps, DMAPointer

from ..kv_cache.deferred import NoPageMap, PageMap
from ._mha_per_tile import (
    BM,
    BN,
    FA_CONVERT_REPLICATION,
    FAPerQContext,
    KV_PREFETCH_STAGES,
    KV_RING_STAGES,
    PV_STAGES,
    PagedTileMeta,
    SP_STAGES,
    _kv_dma_src,
    _kv_dma_src_wide,
    _kv_tile_start,
    _submit_kv_tile_sparse,
)

# Pipe arity: each HVX thread is an independent producer/consumer on the pipes
# below, so every participant count tracks the HVX thread count.
#
# This is the PER-TEAM size, not the launched HVX count -- see
# FA_NUM_HVX_TEAMS. Every row/pair partition and every pipe arity below is
# team-local, so a thread's team-local id (0..FA_NUM_HVX-1) is what indexes
# them, never its raw `thread_id`.
comptime FA_NUM_HVX: Int = 4
comptime FA_PIPE_LOCKSTEP = get_defined_bool["FA_PIPE_LOCKSTEP", True]()
"""Whether the team barriers that keep every thread of a pipe side in one
epoch run (per tile, per work item). The aggregate-total pipes need them;
per-slot pipes (`-D QAIC_SLOT_PIPES=1`) do not."""
# HVX threads that call the crouton converters: one team.
comptime FA_NUM_CROUTON_HVX: Int = 4

# Role-specialized HVX teams. Eight SYMMETRIC HVX threads (one 8-way barrier,
# arity-8 pipes) does not work: `qaic_sync` is a counting barrier and the pipes
# recycle a slot only after exactly N acks. So instead of widening the
# group, aic200 runs TWO DISJOINT teams of FA_NUM_HVX that never join the same
# barrier:
#
#   Team A (T0..3, `is_cvt`) -- K/V row-major -> crouton in, O crouton -> rm out
#   Team B (T4..7, `is_sfm`) -- softmax + the correction/accumulate math
#
# Nothing counts to 8: each barrier and each pipe endpoint stays at FA_NUM_HVX
# because only ONE team ever arrives at any given one, and only Team A (exactly
# 4 threads) enters the crouton converters. The two teams are coupled only by
# explicit pipe handoffs (`q_cr_ready`, `o_acc_ready`), never by a shared
# counting barrier.
#
# aic100 has 4 native HVX threads, so FA_NUM_HVX_TEAMS == 1 there: Team B is
# comptime-empty, `is_cvt` degenerates to the old `is_hvx`, the team-local id
# == `thread_id`, and this file collapses to its pre-team behavior exactly.
comptime FA_NUM_HVX_TEAMS: Int = (
    2 if Int(target_num_hvx_threads()) >= 2 * FA_NUM_HVX else 1
)
comptime FA_NUM_HVX_TOTAL: Int = FA_NUM_HVX * FA_NUM_HVX_TEAMS
# Team-B width is reduced only on the disjoint-team target. Single-team targets
# retain all four participants and therefore preserve the original behavior.
comptime FA_NUM_SFM_HVX: Int = (FA_NUM_HVX if FA_NUM_HVX_TEAMS == 1 else 2)
# Split-barrier launch set: FA_NUM_HVX_TOTAL HVX compute threads
# (T0..FA_NUM_HVX_TOTAL-1) + the HMX thread. Deliberately NOT
# `_mha_per_tile.FA_THREAD_MASK`, which is shared with the non-split fp16
# prefill body and every decode enqueue -- both carry a 4-thread assumption
# (see that file's FA_NUM_HVX comment), so widening it would launch four extra
# threads into bodies that cannot park them. On aic100 this equals
# FA_THREAD_MASK exactly.
comptime FA_THREAD_MASK_SB: UInt32 = UInt32(
    ((1 << FA_NUM_HVX_TOTAL) - 1) | (1 << hmx_thread_id())
)

# True only when the convert and softmax roles land on DISJOINT thread sets.
# It gates the `o_acc_ready` pipe, which fences Team B's `O_acc_cr` finalize
# against Team A's row-major writeback. On a single-team arch both roles run on
# the SAME four threads in program order, so that ordering is already carried by
# the instruction stream -- and the pipe MUST then be skipped, not merely
# redundant: one thread would be both producer and consumer, so the
# `_o_acc_init_sfm` acquire would block on a slot only its own later
# `_convert_to_rm` can release (self-deadlock at the first work-item).
comptime FA_HVX_TEAMS_DISJOINT: Bool = FA_NUM_HVX_TEAMS > 1


@inline(.always)
def _fa_bar_sb(thread_id: UInt32):
    """All-thread rendezvous over the SPLIT-BARRIER launch set.

    `_mha_per_tile._fa_bar` syncs on `FA_THREAD_MASK`, which omits T4-T7 on
    aic200. Threads outside a `sync_threads` mask never satisfy it, so
    calling it here parks Team B one line before the body: T8 then starves on
    `sp_done` acks and Team A on `o_acc_ready`, and the kernel never completes.
    It is shared with the non-split fp16 body and both decode kernels, so this
    path needs its own mask rather than a change there. Identical on aic100,
    where FA_THREAD_MASK_SB == FA_THREAD_MASK.
    """
    comptime assert FA_NUM_HVX_TEAMS == 1 or (
        FA_THREAD_MASK_SB & (UInt32(1) << UInt32(dma_thread_id()))
    ) == UInt32(0), "split FA must not launch the dedicated DMA thread"
    sync_threads[Int(FA_THREAD_MASK_SB)](thread_id)


# TEMPORARY direct-trace ladder for the QK-only probe. `qshim_log(FATAL)` aborts
# the command buffer, so exactly one stage is selected per run. Keep every
# checkpoint in source and advance only this constant:
#   1  T8 entered Q-DMA branch
#   2  Q-DMA submit returned
#   3  Q-DMA completion wait returned
#   4  Q-DMA readiness published to Team A
#   5  T8 acquired Team A's Q-crouton-ready handoff
#   6  T8 entered K/V load
#   7  K-DMA completion wait returned
#   8  V-DMA completion wait returned
#   9  T8 acquired Team A's K/V-convert-ready handoff
#   10 T8 is immediately before the HMX QK call
#   11 HMX QK returned and qk_done was published
#   12 T8 consumed Team B's softmax/P-ready handoff
#   13 HMX-PV returned and pv_done was published
#   14 Team B consumed PV and finalized O-acc
#   15 Team A converted O-acc and T8 completed output DMA
# 0 disables fatal tracing and allows the debug probe to return normally.
comptime _QK_TRACE_STAGE: Int = 0


@inline(.always)
def _qk_trace[stage: Int, msg: StaticString]():
    comptime if _QK_TRACE_STAGE == stage:
        qshim_log(LOG_MASK_FATAL, msg.unsafe_ptr())


# ===----------------------------------------------------------------------=== #
# int8 -> fp16 widen (SM: dragonfly NPU, Hexagon v68, HVX 128B).
#
# Only reachable on the comptime `kv_is_int8` prefill path. int8 has a native
# HVX byte->hword widen (unlike e4m3, which needs a 16-op vlut): sign-extend
# byte->hword (`vunpackb`, natural order) then int16->IEEE-fp16 (`vcvt.hf.h`),
# then a bound `vmpy.hf.hf` by the per-tensor dequant scale (matches the write
# path's `_INT8_KV_INV_SCALE`). The widen writes true dequantized fp16 into the
# same K_rm/V_rm rings the fp16 path DMAs into, so the downstream crouton
# convert / HMX-QK / softmax / HMX-PV / epilogue is byte-identical to fp16 --
# folding the scale here (vs into the softmax/output scale) also keeps the raw
# fp16 S in range. The 1-op `vcvt.hf.b` DE-INTERLEAVES (wrong order), so the
# 2-op `vunpackb`+`vcvt.hf.h` recipe is required.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _vunpackb_i8(vu: SIMD[.int32, 32]) -> SIMD[.int32, 64]:
    """`Vdd.h = vunpack(Vu.b)`: sign-extend 128 int8 -> 128 hwords, natural order.
    """
    return llvm_intrinsic[
        "llvm.hexagon.V6.vunpackb.128B",
        SIMD[.int32, 64],
        has_side_effect=False,
    ](vu)


@inline(.always)
def _vcvt_hf_h_i8(vu: SIMD[.int32, 32]) -> SIMD[.int32, 32]:
    """`Vd.hf = vcvt(Vu.h)`: signed int16 -> IEEE fp16."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vcvt.hf.h.128B",
        SIMD[.int32, 32],
        has_side_effect=False,
    ](vu)


@inline(.always)
def _vmpy_hf_hf_i8(
    a: SIMD[.float16, 64], b: SIMD[.float16, 64]
) -> SIMD[.float16, 64]:
    """`Vd.hf = vmpy(Vu.hf, Vv.hf)`: IEEE fp16 x fp16 (native `*` may emit qf16).
    """
    var res = llvm_intrinsic[
        "llvm.hexagon.V6.vmpy.hf.hf.128B",
        SIMD[.int32, 32],
        has_side_effect=False,
    ](bitcast[.int32, 32](a), bitcast[.int32, 32](b))
    return bitcast[.float16, 64](res)


@inline(.always)
def _widen_i8_to_f16_deq(
    dst_f16: Pointer[UInt8, MutUnsafeAnyOrigin],
    src_i8: Pointer[UInt8, MutUnsafeAnyOrigin],
    elem0: Int,
    n_elems: Int,
    deq: SIMD[.float16, 64],
):
    """Widens `n_elems` int8 codes `src_i8[elem0:]` -> dequantized fp16
    `dst_f16[elem0:]`.

    Element index == byte offset in the int8 buffer and == element offset in
    the fp16 buffer (both `BN * D` elements). `elem0` and `n_elems` must be
    multiples of 128. Result is `float(int8_code) * deq` (exact for the
    power-of-two write-path scale).
    """
    var f16 = dst_f16.unsafe_bitcast[Float16]()
    var i = elem0
    var i_end = elem0 + n_elems
    while i < i_end:
        var vu = bitcast[.int32, 32](src_i8.unsafe_load[width=128](i))
        var hh = _vunpackb_i8(vu)
        var f0 = bitcast[.float16, 64](_vcvt_hf_h_i8(hh.slice[32, offset=0]()))
        var f1 = bitcast[.float16, 64](_vcvt_hf_h_i8(hh.slice[32, offset=32]()))
        f16.unsafe_store[width=64](i, _vmpy_hf_hf_i8(f0, deq))
        f16.unsafe_store[width=64](i + 64, _vmpy_hf_hf_i8(f1, deq))
        i += 128


@inline(.always)
def _widen_i8_to_f16_perchan[
    D: Int,
](
    dst_f16: Pointer[UInt8, MutUnsafeAnyOrigin],
    src_i8: Pointer[UInt8, MutUnsafeAnyOrigin],
    elem0: Int,
    n_elems: Int,
    deq: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """As `_widen_i8_to_f16_deq`, but the dequant is PER-CHANNEL: `deq[0:D]` holds
    one fp16 scale per head_dim channel (this kv-head's FROZEN per-channel
    D-vector), constant across the tile's rows.

    `elem0`, `n_elems` and `D` are multiples of 128, so the 128-channel step
    aligns to `deq[i % D]` / `deq[(i % D) + 64]`.  Result is
    `float(int8_code) * deq[channel]`.  Cheaper than the per-block widen: the
    scale is already one fp16 per lane, contiguous in head_dim order, so the two
    64-lane scale vectors are plain loads (no `_splat_hword` broadcast)."""
    var f16 = dst_f16.unsafe_bitcast[Float16]()
    var i = elem0
    var i_end = elem0 + n_elems
    while i < i_end:
        var ch = i % D
        var vu = bitcast[.int32, 32](src_i8.unsafe_load[width=128](i))
        var hh = _vunpackb_i8(vu)
        var f0 = bitcast[.float16, 64](_vcvt_hf_h_i8(hh.slice[32, offset=0]()))
        var f1 = bitcast[.float16, 64](_vcvt_hf_h_i8(hh.slice[32, offset=32]()))
        f16.unsafe_store[width=64](
            i, _vmpy_hf_hf_i8(f0, deq.unsafe_load[width=64](ch))
        )
        f16.unsafe_store[width=64](
            i + 64, _vmpy_hf_hf_i8(f1, deq.unsafe_load[width=64](ch + 64))
        )
        i += 128


@inline(.always)
def _vror(vu: SIMD[.int32, 32], rt: Int32) -> SIMD[.int32, 32]:
    """`Vd = vror(Vu, Rt)` (`V6_vror`): rotate the 128-byte vector by `Rt` bytes
    so byte `Rt` moves to lane 0 (`out[i] = in[(i + Rt) mod 128]`).  Permute/
    shift unit.  Used to bring an arbitrary hword to lane 0 before the fixed
    replicate-first-hword `vdelta`.  Mirrors the decode kernel's `_vror`."""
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
    hword across the vector), the vendor-proven `QAicHexagonHVX.h:361` idiom.
    Mirrors the decode kernel's `_vdelta`."""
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
    `vdelta` control are compile-time constants.  Mirrors the decode kernel's
    `_splat_hword`."""
    # splatFirstNBytes(2) control: byte i -> i & ~1  (replicate the first
    # hword).
    comptime CTL = bitcast[.int32, 32](
        std_iota[.uint8, 128]() & SIMD[.uint8, 128](0xFE)
    )
    var vi = bitcast[.int32, 32](v)
    comptime if src != 0:
        vi = _vror(vi, Int32(src * 2))
    return bitcast[.float16, 64](_vdelta(vi, CTL))


@__llvm_metadata(`llvm.hexagon_hvx`)
def _widen_i8_to_f16_mxblock[
    D: Int,
    BS: Int,
    aligned_loads: Bool = True,
](
    out_f16: Pointer[Float16, MutUnsafeAnyOrigin],
    in8: Pointer[UInt8, MutUnsafeAnyOrigin],
    scale: Pointer[Float16, MutUnsafeAnyOrigin],
    rows: Int,
):
    """MXINT8 int8 -> f16 widen with a per-`BS`-block scale multiply.

    Mirrors the decode kernel's `_int8_to_f16_mxblock`
    (fa_decode_hvx_ragged_paged.mojo) exactly, on the split-barrier
    prefill's local HVX intrinsic wrappers. `scale` is a per-(row, block) table
    `[rows][D/BS]` fp16 (each row = one KV token's per-block absmax scales); row
    `r`'s block `b` scale is `scale[r*(D/BS)+b]`. Widen via `vunpackb` +
    `vcvt.hf.h` (int8 native, natural order), then multiply each 64-lane fp16
    vector by a scale broadcast built from `64/BS` block scales. Block indices
    are comptime (D, BS comptime; chunks tile the row), so no runtime modulo and
    no runtime-indexed local array in the hot path. A row that is not a whole
    number of 128-int8 chunks (`D % 128 == 64`, the 576-wide MLA latent row)
    ends in one 64-lane vector, widened from a 64-byte load so nothing past
    the row is read.
    """
    comptime assert D % 64 == 0, "MXINT8 widen: head_dim must be 64-lane chunks"
    comptime assert (
        BS <= 64 or D % 128 == 0
    ), "MXINT8 widen: a 64-column row tail needs a block of at most 64"
    comptime CHUNKS = D // 128
    comptime BLK_PER_VEC = 64 // BS
    comptime SB = D // BS  # per-head_dim block count == scale row stride
    comptime ROW_ALIGN = _i8_row_align[D, aligned_loads]()
    comptime LANE64 = std_iota[.int32, 64]()
    var r = 0
    while r < rows:
        var row_off = r * D
        var srow = r * SB
        # Hoisted: one vector load of the row's `SB` fp16 block scales (replaces
        # the per-block scalar VTCM load + splat).  Lanes [SB, 64) are past the
        # row (over-read into the padded scratch tail) and never selected below.
        var sv = scale.unsafe_load[width=64](srow)
        comptime for c in range(CHUNKS):
            var off = row_off + c * 128
            var vu = bitcast[.int32, 32](
                in8.unsafe_load[width=128, alignment=ROW_ALIGN](off)
            )
            var hh = _vunpackb_i8(vu)
            var f0 = bitcast[.float16, 64](
                _vcvt_hf_h_i8(hh.slice[32, offset=0]())
            )
            var f1 = bitcast[.float16, 64](
                _vcvt_hf_h_i8(hh.slice[32, offset=32]())
            )
            # Block index at the start of each 64-lane vector (comptime).
            comptime blk0 = (c * 128) // BS
            comptime blk1 = (c * 128 + 64) // BS
            # Broadcast each block scale across the vector on the permute unit
            # (vs a scalar load + GPR splat), merged across sub-blocks by the
            # comptime lane predicate.  Same values/lanes as `scale[srow + blk]`
            # -> bit-identical `vmpy` operands.
            var s0 = _splat_hword[blk0](sv)
            comptime for kk in range(1, BLK_PER_VEC):
                s0 = LANE64.ge(SIMD[.int32, 64](kk * BS)).select(
                    _splat_hword[blk0 + kk](sv), s0
                )
            out_f16.unsafe_store[width=64](off, _vmpy_hf_hf_i8(f0, s0))
            # BS >= 128: both 64-lane halves share ONE scale block (`blk1 ==
            # blk0`) -> reuse the `f0` broadcast, bit-identical.  Mirrors the
            # decode kernel's `_int8_to_f16_mxblock`.  BS <= 64: build `s1`
            # separately (path unchanged).
            comptime if blk1 == blk0:
                out_f16.unsafe_store[width=64](off + 64, _vmpy_hf_hf_i8(f1, s0))
            else:
                var s1 = _splat_hword[blk1](sv)
                comptime for kk in range(1, BLK_PER_VEC):
                    s1 = LANE64.ge(SIMD[.int32, 64](kk * BS)).select(
                        _splat_hword[blk1 + kk](sv), s1
                    )
                out_f16.unsafe_store[width=64](off + 64, _vmpy_hf_hf_i8(f1, s1))
        comptime if D % 128 != 0:
            comptime off_t = CHUNKS * 128
            var vt = bitcast[.int32, 32](
                in8.unsafe_load[width=64, alignment=min(ROW_ALIGN, 64)](
                    row_off + off_t
                ).join(SIMD[.uint8, 64](0))
            )
            var ht = _vunpackb_i8(vt)
            var ft = bitcast[.float16, 64](
                _vcvt_hf_h_i8(ht.slice[32, offset=0]())
            )
            comptime blkt = off_t // BS
            var st = _splat_hword[blkt](sv)
            comptime for kk in range(1, BLK_PER_VEC):
                st = LANE64.ge(SIMD[.int32, 64](kk * BS)).select(
                    _splat_hword[blkt + kk](sv), st
                )
            out_f16.unsafe_store[width=64](
                row_off + off_t, _vmpy_hf_hf_i8(ft, st)
            )
        r += 1


# ===----------------------------------------------------------------------=== #
# Fused MXINT8 int8 -> HMX crouton builders (dragonfly NPU, Hexagon v68, HVX 128B).
#
# Fuse the int8 -> fp16 per-block-32 widen INTO the crouton pack, for
# both K (`cm`, contraction = head_dim) and V (`rm`, contraction = token),
# replacing the two-step "widen into K_rm/V_rm fp16, then generic pack". The
# per-load widen+scale is the exact 64-lane slice of `_widen_i8_to_f16_mxblock`
# relocated onto the logical [token, head_dim] fp16 BEFORE the crouton
# shuffle/transpose network -- so the crouton output is bit-identical to the
# two-step path (validate with `assert_equal`, not a tolerance).
#
# Ports (read into scratchpad, not copied): the V builder mirrors the vendor
# `convert_weights_inner_large_aligned_ndim` (large-aligned rm path); the K
# builder mirrors `qaic_convert_transposed_weights_to_d32_16b`'s
# `transform32x64` (large-aligned + nIsPadded + kIsPadded cm path). Fused for
# every 64-lane head dim with `BN % 32 == 0` (a row that ends on a half chunk,
# `D % 128 == 64` like the 576-wide MLA latent row, widens its last 64 columns
# from a 64-byte load); every other shape falls back to the existing two-step
# via the `_convert` comptime gate.
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _vshuffvdd(
    vu: SIMD[.int32, 32], vv: SIMD[.int32, 32], rt: Int32
) -> SIMD[.int32, 64]:
    """`vshuff(Vu,Vv,Rt)` (`V6_vshuffvdd`): element-interleave two 128B vectors
    into a vector pair (lo = `slice[32, 0]`, hi = `slice[32, 32]`). `Rt` selects
    the element granularity (-2 => 2-byte hword interleave; +2*pass => the HMX
    transpose butterfly stride). Mirrors the decode kernel's `_vshuffvdd`."""
    return llvm_intrinsic[
        "llvm.hexagon.V6.vshuffvdd.128B",
        SIMD[.int32, 64],
        has_side_effect=False,
    ](vu, vv, rt)


@inline(.always)
def _i8_row_align[D: Int, declared: Bool]() -> Int:
    """Alignment provable for every int8 token row of a `D`-wide tile: the ring
    slot is `HMX_ALIGNMENT`-aligned and row `t` sits at `t * D`, so 128 when
    `D % 128 == 0` and 64 otherwise (a 576-wide row puts odd tokens on a 64 B
    boundary). `declared=False` leaves the load undeclared (A/B only)."""
    comptime assert D % 64 == 0, "int8 row alignment needs a 64-lane head dim"
    comptime if not declared:
        return 1
    elif D % 128 == 0:
        return 128
    else:
        return 64


@inline(.always)
def _widen_hd64_with_scale[
    D: Int,
    BS: Int,
    hd0: Int,
    aligned_loads: Bool = True,
](
    in8_row: Pointer[UInt8, MutUnsafeAnyOrigin],
    sv: SIMD[.float16, 64],
) -> SIMD[
    .float16, 64
]:
    """`_widen_hd64_scaled` with the token's scale vector already loaded, so a
    builder can load it once per token and widen every 64-column slab from
    it (the scale-table load is a VLIW packet of its own per call)."""
    comptime assert D % 64 == 0 and hd0 % 64 == 0 and hd0 + 64 <= D
    comptime TAIL = (D % 128 != 0) and (hd0 + 64 == D)
    comptime base128 = hd0 & ~127
    comptime HALF = 0 if (hd0 % 128 == 0) else 32
    comptime BLK_PER_VEC = 64 // BS
    comptime LANE64 = std_iota[.int32, 64]()
    comptime ROW_ALIGN = _i8_row_align[D, aligned_loads]()

    var vu: SIMD[.int32, 32]
    comptime if TAIL:
        vu = bitcast[.int32, 32](
            in8_row.unsafe_load[width=64, alignment=min(ROW_ALIGN, 64)](
                hd0
            ).join(SIMD[.uint8, 64](0))
        )
    else:
        vu = bitcast[.int32, 32](
            in8_row.unsafe_load[width=128, alignment=ROW_ALIGN](base128)
        )
    var hh = _vunpackb_i8(vu)
    var f = bitcast[.float16, 64](_vcvt_hf_h_i8(hh.slice[32, offset=HALF]()))

    # Same scale broadcast/merge as `_widen_i8_to_f16_mxblock` -> identical
    # `vmpy` operands, hence bit-identical output.
    comptime blk0 = hd0 // BS
    var s = _splat_hword[blk0](sv)
    comptime for kk in range(1, BLK_PER_VEC):
        s = LANE64.ge(SIMD[.int32, 64](kk * BS)).select(
            _splat_hword[blk0 + kk](sv), s
        )
    return _vmpy_hf_hf_i8(f, s)


@inline(.always)
def _widen_hd64_scaled[
    D: Int,
    BS: Int,
    hd0: Int,
    aligned_loads: Bool = True,
](
    in8_row: Pointer[UInt8, MutUnsafeAnyOrigin],
    sc_row: Pointer[Float16, MutUnsafeAnyOrigin],
) -> SIMD[.float16, 64]:
    """Widens the 64 head_dim-contiguous int8 codes `in8_row[hd0:hd0+64]` at a
    fixed token to per-`BS`-block-scaled fp16.

    Bit-identical to the 64-lane slice of `_widen_i8_to_f16_mxblock` that writes
    `out[token*D + hd0 : +64]`: same `vunpackb` + `vcvt.hf.h` widen, same
    permute-unit `_splat_hword` scale broadcast, just relocated so the builders
    can feed it straight into the crouton shuffle/transpose network.

    `in8_row` is the int8 ring at the token's row base (`token*D`); `sc_row` the
    fp16 per-block scale tile at the token's scale-row base (`token*(D//BS)`).
    `hd0` is a comptime head_dim base (a multiple of 64). The aligned
    128-int8 load at `hd0 & ~127` stays inside the token row except for the
    last 64 columns of a `D % 128 == 64` row, which come from a 64-byte load
    (same widen, nothing past the row is read); the `width=64` scale load
    over-reads lanes `[D//BS, 64)` into the scale ring's tail pad (never
    selected), like `_widen_i8_to_f16_mxblock`.
    """
    return _widen_hd64_with_scale[D, BS, hd0, aligned_loads](
        in8_row, sc_row.unsafe_load[width=64](0)
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _rm_i8_to_crouton_mxblock[
    D: Int,
    BS: Int,
    sc_hoist: Bool = True,
    aligned_loads: Bool = True,
    _BN: Int = BN,
    ROW_PITCH: Int = D,
    SC_STRIDE: Int = D // BS,
](
    V_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    V_rm_i8: Pointer[UInt8, MutUnsafeAnyOrigin],
    Vsc: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_rows: Int,
    thread_id: UInt32,
):
    """Fused int8 -> `rm` HMX crouton (V; contraction = token).

    Vendor `convert_weights_inner_large_aligned_ndim` with the aligned fp16 load
    swapped for `_widen_hd64_scaled`: per token-pair, widen 64 head_dim channels
    at two consecutive tokens, `vshuff(-2)` to interleave the pair, store lo ->
    n-group, hi -> n-group+1. The HVX threads own disjoint tokens and write
    disjoint full 128B output vectors (no masking, no cross-thread dep).
    Partial-tile tokens (`>= kv_rows`) widen to 0.0, bit-exact vs the fp16
    zero-pad. `outDims = {1, D/32, align(_BN,4)*32}`; `getXYZ` = plain 3D
    stride.

    `sc_hoist`: walk the token pair outside the head_dim slabs and load each
    token's scale vector once per builder call instead of once per slab (the
    scale-table load is its own VLIW packet); every store address is comptime,
    so the order of the stores is free. Off keeps the vendor loop nest.

    Token `t`'s codes sit at `V_rm_i8 + t * ROW_PITCH` and its scales at
    `Vsc + t * SC_STRIDE` (fp16 elements): the defaults are a packed row and a
    packed scale table; a fused row keeps its scales after the codes.
    """
    comptime N_STRIDE = ((_BN + 3) & ~3) * 32  # align(BN,4)*32 crouton n-stride
    var v_cr = V_cr.unsafe_bitcast[Float16]()
    var tid = Int(thread_id)

    comptime for i in range(_BN // 32):
        comptime k32 = 32 * i  # token-block base
        comptime out_idx = 1024 * i  # 8*2*32*2 per 32-token k-block
        comptime if sc_hoist:
            comptime for m in range(32 // (4 * FA_NUM_HVX)):
                comptime for k2 in range(2):
                    var k_id0 = k32 + 4 * tid + 4 * FA_NUM_HVX * m + 2 * k2
                    var k_id1 = k_id0 + 1
                    var live0 = k_id0 < kv_rows
                    var live1 = k_id1 < kv_rows
                    var sv0 = SIMD[.float16, 64](0)
                    var sv1 = SIMD[.float16, 64](0)
                    if live0:
                        sv0 = Vsc.unsafe_load[width=64](k_id0 * SC_STRIDE)
                    if live1:
                        sv1 = Vsc.unsafe_load[width=64](k_id1 * SC_STRIDE)
                    var z = out_idx + ((tid + FA_NUM_HVX * m) * 2 + k2) * 64
                    comptime for n32 in range(0, D, 64):
                        comptime ng_lo = (n32 // 32) * N_STRIDE
                        comptime ng_hi = (n32 // 32 + 1) * N_STRIDE
                        var in0 = SIMD[.int32, 32](0)
                        if live0:
                            in0 = bitcast[.int32, 32](
                                _widen_hd64_with_scale[
                                    D, BS, n32, aligned_loads
                                ](V_rm_i8.unsafe_offset(k_id0 * ROW_PITCH), sv0)
                            )
                        var in1 = SIMD[.int32, 32](0)
                        if live1:
                            in1 = bitcast[.int32, 32](
                                _widen_hd64_with_scale[
                                    D, BS, n32, aligned_loads
                                ](V_rm_i8.unsafe_offset(k_id1 * ROW_PITCH), sv1)
                            )
                        var pair = _vshuffvdd(in1, in0, Int32(-2))
                        var lo = bitcast[.float16, 64](
                            pair.slice[32, offset=0]()
                        )
                        var hi = bitcast[.float16, 64](
                            pair.slice[32, offset=32]()
                        )
                        v_cr.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                            ng_lo + z, lo
                        )
                        v_cr.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                            ng_hi + z, hi
                        )
        else:
            comptime for n32 in range(0, D, 64):  # head_dim slab (nIncr = 64)
                comptime ng_lo = (n32 // 32) * N_STRIDE
                comptime ng_hi = (n32 // 32 + 1) * N_STRIDE
                comptime for m in range(32 // (4 * FA_NUM_HVX)):
                    comptime for k2 in range(2):
                        var k_id0 = k32 + 4 * tid + 4 * FA_NUM_HVX * m + 2 * k2
                        var k_id1 = k_id0 + 1
                        var in0 = SIMD[.int32, 32](0)
                        if k_id0 < kv_rows:
                            in0 = bitcast[.int32, 32](
                                _widen_hd64_scaled[D, BS, n32, aligned_loads](
                                    V_rm_i8.unsafe_offset(k_id0 * ROW_PITCH),
                                    Vsc.unsafe_offset(k_id0 * SC_STRIDE),
                                )
                            )
                        var in1 = SIMD[.int32, 32](0)
                        if k_id1 < kv_rows:
                            in1 = bitcast[.int32, 32](
                                _widen_hd64_scaled[D, BS, n32, aligned_loads](
                                    V_rm_i8.unsafe_offset(k_id1 * ROW_PITCH),
                                    Vsc.unsafe_offset(k_id1 * SC_STRIDE),
                                )
                            )
                        var pair = _vshuffvdd(in1, in0, Int32(-2))
                        var lo = bitcast[.float16, 64](
                            pair.slice[32, offset=0]()
                        )
                        var hi = bitcast[.float16, 64](
                            pair.slice[32, offset=32]()
                        )
                        var z = out_idx + ((tid + FA_NUM_HVX * m) * 2 + k2) * 64
                        v_cr.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                            ng_lo + z, lo
                        )
                        v_cr.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                            ng_hi + z, hi
                        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _cm_i8_to_crouton_mxblock[
    D: Int,
    BS: Int,
    sc_hoist: Bool = True,
    aligned_loads: Bool = True,
    _BN: Int = BN,
    ROW_PITCH: Int = D,
    SC_STRIDE: Int = D // BS,
](
    K_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    K_rm_i8: Pointer[UInt8, MutUnsafeAnyOrigin],
    Ksc: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_rows: Int,
    thread_id: UInt32,
):
    """Fused int8 -> `cm` HMX crouton (K; contraction = head_dim).

    Vendor `qaic_convert_transposed_weights_to_d32_16b` / `transform32x64`
    (large-aligned + nIsPadded + kIsPadded) with the aligned fp16 load swapped
    for `_widen_hd64_scaled`: the HVX threads split each 32-token group evenly,
    run the `transposeHMX` butterfly, then a per-row `vror` + predicated store.
    They write disjoint lane windows of the SAME 128B output vectors via
    `masked_store` -- the exact lane-precise store the vendor's
    `StoreHVX(.., mask)` relies on (no RMW, so no cross-thread race; the store
    address offset is fully comptime and 128B aligned). Partial-tile tokens
    widen to 0.0, bit-exact vs the fp16 zero-pad.
    `outDims = {1, _BN/32, align(D,4)*32}`;
    `origInDims = {1, kv_tile, D}` row-major.

    `sc_hoist`: load each of this thread's `rows` token scale vectors once per
    32-token group and reuse them across the head_dim blocks (they stay live
    across the butterfly: `rows` extra vector registers). Off reloads per
    block.

    Token `t`'s codes sit at `K_rm_i8 + t * ROW_PITCH` and its scales at
    `Ksc + t * SC_STRIDE` (fp16 elements), as in `_rm_i8_to_crouton_mxblock`.
    """
    comptime assert FA_NUM_HVX == 4 or FA_NUM_HVX == 8
    comptime rows = 32 // FA_NUM_HVX
    comptime K_STRIDE = ((D + 3) & ~3) * 32  # align(D,4)*32 crouton k-stride
    comptime LANE64i = std_iota[.int32, 64]()
    var k_cr = K_cr.unsafe_bitcast[Float16]()
    var tid = Int(thread_id)
    var n = tid * rows  # this thread's token-row base within the 32-group

    # Runtime per-thread lane window; bit-precise -> no read-modify-write and
    # disjoint across the HVX threads.
    comptime window_width = rows * 2
    var window = LANE64i.ge(SIMD[.int32, 64](window_width * tid)) & LANE64i.lt(
        SIMD[.int32, 64](window_width * (tid + 1))
    )

    comptime for n32 in range(0, _BN, 32):  # token group (outNOffset = n32>>5)
        comptime out_n = (n32 // 32) * K_STRIDE
        var sv_vals = Array[SIMD[.float16, 64], rows](
            fill=SIMD[.float16, 64](0)
        )
        comptime if sc_hoist:
            comptime for ni in range(rows):
                var token = n32 + n + ni
                if token < kv_rows:
                    sv_vals[ni] = Ksc.unsafe_load[width=64](token * SC_STRIDE)
        comptime for k32 in range(0, D, 64):  # head_dim block
            var n_vals = Array[SIMD[.int32, 32], rows](uninitialized=True)
            comptime for ni in range(rows):
                var token = n32 + n + ni
                var v = SIMD[.int32, 32](0)
                if token < kv_rows:
                    comptime if sc_hoist:
                        v = bitcast[.int32, 32](
                            _widen_hd64_with_scale[D, BS, k32, aligned_loads](
                                K_rm_i8.unsafe_offset(token * ROW_PITCH),
                                sv_vals[ni],
                            )
                        )
                    else:
                        v = bitcast[.int32, 32](
                            _widen_hd64_scaled[D, BS, k32, aligned_loads](
                                K_rm_i8.unsafe_offset(token * ROW_PITCH),
                                Ksc.unsafe_offset(token * SC_STRIDE),
                            )
                        )
                n_vals[ni] = v

            # transposeHMX butterfly, doubling the row group each pass.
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

            comptime for k in range(0, 64, rows * 2):  # k in {0,16,32,48}
                comptime store_idx = out_n + (k32 * 32 + k * 32)
                comptime for ki in range(rows):
                    var rotated = _vror(n_vals[ki], Int32((k - n * 2) * 2))
                    masked_store[size=64, alignment=128](
                        value=bitcast[.float16, 64](rotated),
                        addr=k_cr.unsafe_offset(store_idx).unsafe_offset(
                            ki * 64
                        ),
                        mask=window,
                    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _kvshared_i8_to_croutons_mxblock[
    D: Int,
    BS: Int,
    sc_hoist: Bool = True,
    aligned_loads: Bool = True,
    _BN: Int = BN,
](
    K_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    V_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    rm_i8: Pointer[UInt8, MutUnsafeAnyOrigin],
    sc: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_rows: Int,
    thread_id: UInt32,
):
    """Fused int8 -> BOTH HMX croutons of one shared K/V row (MLA absorbed
    decode: the latent row is K and V).

    `_cm_i8_to_crouton_mxblock` and `_rm_i8_to_crouton_mxblock` each widen the
    row; here every 64-column slab of this thread's `rows` tokens is widened
    ONCE and fed to both packs: the `rm` pair-shuffle first (adjacent tokens
    of the group, `vshuff(-2)`, lo -> n-group, hi -> n-group+1), then the `cm`
    `transposeHMX` butterfly and lane-window stores, which consume the
    registers. Every store address is comptime, so which thread emits a
    given V pair is free; the bytes equal the two single-crouton builders'
    (`test_fa_int8_crouton_bytecmp`).
    """
    comptime SB = D // BS
    comptime assert FA_NUM_HVX == 4 or FA_NUM_HVX == 8
    comptime rows = 32 // FA_NUM_HVX
    comptime K_STRIDE = ((D + 3) & ~3) * 32  # align(D,4)*32 crouton k-stride
    comptime N_STRIDE = ((_BN + 3) & ~3) * 32  # align(BN,4)*32 crouton n-stride
    comptime LANE64i = std_iota[.int32, 64]()
    var k_cr = K_cr.unsafe_bitcast[Float16]()
    var v_cr = V_cr.unsafe_bitcast[Float16]()
    var tid = Int(thread_id)
    var n = tid * rows  # this thread's token-row base within the 32-group

    comptime window_width = rows * 2
    var window = LANE64i.ge(SIMD[.int32, 64](window_width * tid)) & LANE64i.lt(
        SIMD[.int32, 64](window_width * (tid + 1))
    )

    comptime for n32 in range(0, _BN, 32):  # token group
        comptime out_n = (n32 // 32) * K_STRIDE
        comptime out_idx = 1024 * (n32 // 32)  # rm: 8*2*32*2 per 32-token block
        var sv_vals = Array[SIMD[.float16, 64], rows](
            fill=SIMD[.float16, 64](0)
        )
        comptime if sc_hoist:
            comptime for ni in range(rows):
                var token = n32 + n + ni
                if token < kv_rows:
                    sv_vals[ni] = sc.unsafe_load[width=64](token * SB)
        comptime for k32 in range(0, D, 64):  # head_dim slab
            var n_vals = Array[SIMD[.int32, 32], rows](uninitialized=True)
            comptime for ni in range(rows):
                var token = n32 + n + ni
                var v = SIMD[.int32, 32](0)
                if token < kv_rows:
                    comptime if sc_hoist:
                        v = bitcast[.int32, 32](
                            _widen_hd64_with_scale[D, BS, k32, aligned_loads](
                                rm_i8.unsafe_offset(token * D), sv_vals[ni]
                            )
                        )
                    else:
                        v = bitcast[.int32, 32](
                            _widen_hd64_scaled[D, BS, k32, aligned_loads](
                                rm_i8.unsafe_offset(token * D),
                                sc.unsafe_offset(token * SB),
                            )
                        )
                n_vals[ni] = v

            # rm (V): adjacent token pairs of this thread's rows.
            comptime ng_lo = (k32 // 32) * N_STRIDE
            comptime ng_hi = (k32 // 32 + 1) * N_STRIDE
            comptime for j in range(rows // 2):
                var pair = _vshuffvdd(
                    n_vals[2 * j + 1], n_vals[2 * j], Int32(-2)
                )
                var z = out_idx + ((n >> 1) + j) * 64
                v_cr.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                    ng_lo + z, bitcast[.float16, 64](pair.slice[32, offset=0]())
                )
                v_cr.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                    ng_hi + z,
                    bitcast[.float16, 64](pair.slice[32, offset=32]()),
                )

            # cm (K): transposeHMX butterfly, doubling the row group each pass.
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

            comptime for k in range(0, 64, rows * 2):  # k in {0,16,32,48}
                comptime store_idx = out_n + (k32 * 32 + k * 32)
                comptime for ki in range(rows):
                    var rotated = _vror(n_vals[ki], Int32((k - n * 2) * 2))
                    masked_store[size=64, alignment=128](
                        value=bitcast[.float16, 64](rotated),
                        addr=k_cr.unsafe_offset(store_idx).unsafe_offset(
                            ki * 64
                        ),
                        mask=window,
                    )


@inline(.never)
def _rm_f16_to_crouton[
    D: Int,
    _BN: Int = BN,
](
    V_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    V_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    kv_rows: Int,
    thread_id: UInt32,
):
    """Thin team-sized wrapper over the shared 32-wide-tail-capable builder."""
    _rm_f16_to_crouton_impl[D, _BN, FA_NUM_HVX](V_cr, V_rm, kv_rows, thread_id)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _copy_resident_rows[
    dtype: DType,
    //,
    D: Int,
    _BN: Int,
](
    K_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    resident: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    rows: ImmPointer[Int32, ImmUnsafeUntrackedOrigin],
    kv_rows: Int,
    team_tid: UInt32,
):
    """Copies this convert thread's share of a sparse key tile from the
    resident latent rows: tile row `r` takes resident row `rows[r]`.

    The same bytes the DDR gather writes, so the convert after it is
    unchanged; rows past `kv_rows` are left to `_convert`'s zero-pad. Runs
    before `_convert`'s all-HVX barrier, which orders it before every
    thread's crouton read of the tile.
    """
    comptime W = HVX_VECTOR_SIZE // size_of[Scalar[dtype]]()
    comptime assert D % W == 0, "a latent row is whole HVX vectors"
    comptime rpt = _BN // FA_NUM_HVX
    var dst = K_rm.unsafe_bitcast[Scalar[dtype]]()
    var r0 = Int(team_tid) * rpt
    var r1 = min(r0 + rpt, kv_rows)
    for r in range(r0, r1):
        var src = resident.unsafe_offset(Int(rows.unsafe_offset(r)[]) * D)
        comptime for c in range(0, D, W):
            dst.unsafe_store[width=W, alignment=HVX_VECTOR_SIZE](
                r * D + c,
                src.unsafe_load[width=W, alignment=HVX_VECTOR_SIZE](c),
            )


@inline(.never)
def _cm_f16_to_crouton[
    D: Int,
    _BN: Int = BN,
](
    K_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    K_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    kv_rows: Int,
    thread_id: UInt32,
):
    """Thin team-sized wrapper over the shared 32-wide-tail-capable builder."""
    _cm_f16_to_crouton_impl[D, _BN, FA_NUM_HVX](K_cr, K_rm, kv_rows, thread_id)


@inline(.always)
def _mma_qk[
    dtype: DType,
    //,
    N_Q: Int,
    debug_qk_only: Bool = False,
    skip_empty: Bool = False,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    sp_stage: Int,
    K_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    qk_dims: HMXMatmulDims,
    qk_done_producer: QaicPipelineProducer[
        SP_STAGES, num_consumers=FA_NUM_SFM_HVX
    ],
    n_live_q: Int = N_Q,
):
    """HMX Q·K^T dispatch (T4 / HMX thread).

    Callers guard on `is_hmx`. `K_cr` points at the ready crouton tile
    in the chunk-resident CR buffer; convert->QK ordering is gated at CHUNK
    granularity by the caller's `chunk_ready` handoff (not per-tile here).
    Pipe wiring:

    - `qk_done_producer.wait()` at entry: reserve a free S ring slot before
      writing S (producer back-pressure; the 4 HVX consumer acks after
      softmax reads S release a slot, bounding T4 QK-ahead to SP_STAGES).
    - `qk_done_producer.done()` at tail: S ready; HVX-softmax consumers can
      proceed.
    """
    # Reserve a free S ring slot before HMX-QK writes S (back-pressure
    # bounds T4 QK-ahead to SP_STAGES; HVX acks after reading S).
    _ = qk_done_producer.wait()
    comptime for q in range(N_Q):
        var Q_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].Q_cr
        )
        var S_curr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].S_addr[sp_stage]
        )
        comptime if debug_qk_only and q == 0:
            _qk_trace[10, msg="[TRACE] T8 ENTERING QK CALL\n"]()
        # Verify skips the M tiles past its live rows (always a suffix).
        var live = True
        comptime if skip_empty:
            live = q < n_live_q
        if live:
            _ = hmx_crouton_matmul_16b(
                S_curr_q,
                Q_cr_q,
                K_cr,
                Pointer(to=qk_dims),
                clear_acc=True,
                write_dst=True,
            )
    # HMX-QK has now read K_cr; signal HVX-softmax that S is ready. The
    # chunk's crouton lifetime is managed by the caller's `chunk_ready`
    # consumer (freed after this chunk's last MMA-PV read), not here.
    qk_done_producer.done()


@inline(.always)
def _mma_pv[
    dtype: DType,
    //,
    head_dim: Int,
    N_Q: Int,
    skip_empty: Bool = False,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    p_sp_stage: Int,
    pv_write_slot: Int,
    V_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    pv_dims: HMXMatmulDims,
    sp_done_consumer: QaicPipelineConsumer[
        SP_STAGES, num_producers=FA_NUM_SFM_HVX
    ],
    pv_done_producer: QaicPipelineProducer[
        PV_STAGES, num_consumers=FA_NUM_SFM_HVX
    ],
    n_live_q: Int = N_Q,
):
    """HMX P·V dispatch (T4 / HMX thread).

    Callers guard on `is_hmx`. `p_sp_stage` selects the P_addr ring
    slot to read, `pv_write_slot` the PV_cr ring slot to write. V_cr
    readiness is caller responsibility (the chunk holding this V tile was
    croutonised and `chunk_ready`-acked before this chunk's compute began).
    Pipe wiring is fully encapsulated:

    - `sp_done_consumer.wait()` at entry: wait for HVX-softmax to have
      written P_addr[p_sp_stage]. `done()` at tail: HMX-PV has read P; the
      slot can be recycled by the next softmax.
    - `pv_done_producer.wait()` at entry: reserve a free PV ring slot before
      writing PV_cr[pv_write_slot]. `done()` at tail: PV is ready for the
      next HVX deferred-Phase-C / epilogue read.
    """
    _ = sp_done_consumer.wait()
    _ = pv_done_producer.wait()

    comptime D = head_dim
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    comptime PV_SLOT_BYTES: Int = BM * D * DT_BYTES
    comptime for q in range(N_Q):
        var P_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].P_addr[p_sp_stage]
        )
        var PV_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].PV_cr
        )
        var pv_write_ptr = PV_cr_q.unsafe_offset(pv_write_slot * PV_SLOT_BYTES)
        # Verify skips the M tiles past its live rows (always a suffix).
        var live = True
        comptime if skip_empty:
            live = q < n_live_q
        if live:
            _ = hmx_crouton_matmul_16b(
                pv_write_ptr,
                P_q,
                V_cr,
                Pointer(to=pv_dims),
                clear_acc=True,
                write_dst=True,
            )
    # HMX-PV has now read P[p_sp_stage]; ack sp_done so softmax can recycle
    # the slot. PV_cr[pv_write_slot] is written; signal HVX/epilogue readers.
    sp_done_consumer.done()
    pv_done_producer.done()


@__llvm_metadata(`llvm.hexagon_hvx`)
def _softmax[
    dtype: DType,
    //,
    N_Q: Int,
    _BN: Int,
    local_window: Int,
    lazy_rescale_threshold: Float32,
    causal: Bool,
    instrumented: Bool,
    debug_qk_only: Bool = False,
    rows_per_pos: Int = 1,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    sm: FAOnlineSoftmax[
        dtype,
        BM,
        _BN,
        FA_NUM_SFM_HVX,
        local_window,
        lazy_rescale_threshold,
        causal,
    ],
    sp_stage: Int,
    team_tid: UInt32,
    scale: Scalar[dtype],
    kv_len: Int,
    kv_tile_start: Int,
    kvi: Int,
    q_global_base_arr: Array[Int, N_Q],
    q_rows_arr: Array[Int, N_Q],
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
    sp_done_producer: QaicPipelineProducer[
        SP_STAGES, num_producers=FA_NUM_SFM_HVX
    ],
    qk_done_consumer: QaicPipelineConsumer[
        SP_STAGES, num_consumers=FA_NUM_SFM_HVX
    ],
):
    """HVX online-softmax (T0-T3 / HVX threads).

    Callers guard on `is_hvx`. Pipe wiring:

    - `qk_done_consumer.wait()` at entry: wait for T4's HMX-QK(kvi) done
      before reading S. `done()` at tail (after S has been read): T4 can
      recycle the S ring slot.
    - `sp_done_producer.wait()` at entry: reserve a free P ring slot before
      writing P (producer back-pressure; the T4 consumer ack after HMX-PV
      reads P releases a slot, bounding HVX softmax-ahead to SP_STAGES).
      `done()` at tail: T4-consumer HMX-PV(kvi) in the next iter can
      proceed.
    """
    _ = qk_done_consumer.wait()
    _ = sp_done_producer.wait()
    comptime for q in range(N_Q):
        var S_curr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].S_addr[sp_stage]
        )
        var P_curr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].P_addr[sp_stage]
        )
        var rs_q = q_ctx[q].rs
        var corr_q = q_ctx[q].corr
        var q_global_base_q = q_global_base_arr[q]
        var q_rows_q = q_rows_arr[q]
        var s_p = S_curr_q.unsafe_bitcast[Scalar[dtype]]()
        var p_p = P_curr_q.unsafe_bitcast[Scalar[dtype]]()
        # Slot 7 (mask_d) is retained for profile-bench readback
        # continuity; the mask is fused into update_and_write_p, so
        # this interval is essentially zero.
        comptime if instrumented and q == 0:
            if team_tid == 0:
                tile_ts_buf.unsafe_offset(kvi * 16 + 7)[] = read_cycle_counter()
        sm.update_and_write_p[
            instrumented=instrumented,
            interleaved=True,
            head_parallel=True,
            rows_per_pos=rows_per_pos,
        ](
            s_p,
            p_p,
            rs_q,
            corr_q,
            team_tid,
            scale,
            kv_len,
            kv_tile_start,
            q_global_base_q,
            q_rows_q,
            tile_ts_buf,
            kvi,
            head_idx=q,
        )
    # softmax has now read S; ack the qk_done slot (deferred from
    # the wait() above) so HMX-QK can recycle the S ring slot.
    qk_done_consumer.done()

    # Non-syncing stamp: HVX-T0's local timestamp of softmax-done,
    # before the sp_done handoff.
    comptime if instrumented:
        if team_tid == 0:
            tile_ts_buf.unsafe_offset(kvi * 16 + 6)[] = read_cycle_counter()

    # Each HVX thread (producer) signals softmax(K) done on the P ring
    # after writing P_addr[K % SP_STAGES]; num_producers=FA_NUM_HVX, so the slot
    # releases to T4 once all four acks land. T4 (consumer) waits before
    # HMX-PV(K) in the next iteration. This pipe is the sync gate.
    sp_done_producer.done()


@inline(.always)
def _submit_kv_scale_tile[
    head_dim: Int,
    mx_block: Int,
    paged: Bool,
    kv_ring: Int = KV_RING_STAGES,
    # One latent row serving as K and V: its scales are one tile too, so the
    # caller aliases `Vsc_addr` to `Ksc_addr` and only the K DMA is issued.
    kv_shared: Bool = False,
    # MLA prefill: the K scale tile row is `head_dim / mx_block` wide, of which
    # the cache supplies the first `(head_dim - k_rope_dim) / mx_block` (the
    # rope scales come with the rope tile); the V scale row is `v_dim` based.
    k_rope_dim: Int = 0,
    v_dim: Int = head_dim,
](
    tile_start: Int,
    rows: Int,
    slot: Int,
    thread_id: UInt32,
    Ksc_addr: Array[Int, kv_ring],
    Vsc_addr: Array[Int, kv_ring],
    scale_k_base: Pointer[Float16, MutUnsafeAnyOrigin],
    scale_v_base: Pointer[Float16, MutUnsafeAnyOrigin],
    scale_paged_meta: PagedTileMeta,
    mut Ksc_handles: Array[UInt32, kv_ring],
    mut Vsc_handles: Array[UInt32, kv_ring],
):
    """MXINT8-only: submit one KV tile's per-block K/V scale DMAs into scale-ring
    slot `slot`.

    The scale tiles are `rows x (head_dim / mx_block)` fp16 -- a few hundred
    bytes -- so their cost is almost entirely per-descriptor, which is why the
    submit is worth hoisting off the tile's serial path. DMA-only role; callers
    gate with `if is_dma:` and `comptime if mx_block > 0:`.
    """
    comptime _SB_L = head_dim // mx_block
    comptime _SB_KC = (head_dim - k_rope_dim) // mx_block
    comptime _SB_V = v_dim // mx_block
    var s_off = _kv_dma_src[paged, elem_bytes=2](
        scale_k_base.unsafe_bitcast[UInt8](),
        0,
        tile_start,
        scale_paged_meta.row_stride_elems,
        scale_paged_meta,
    )
    Ksc_handles[slot] = DMAOps.submit_2d_unsafe(
        thread_id,
        s_off,
        Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=Ksc_addr[slot]),
        UInt32(rows),
        UInt32(_SB_KC * 2),
        UInt32(_SB_L * 2),
        UInt32(scale_paged_meta.row_stride_elems * 2),
        True,
        0,
    )
    comptime if not kv_shared:
        var v_s_off = _kv_dma_src[paged, elem_bytes=2](
            scale_v_base.unsafe_bitcast[UInt8](),
            0,
            tile_start,
            scale_paged_meta.row_stride_elems,
            scale_paged_meta,
        )
        Vsc_handles[slot] = DMAOps.submit_2d_unsafe(
            thread_id,
            v_s_off,
            Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=Vsc_addr[slot]
            ),
            UInt32(rows),
            UInt32(_SB_V * 2),
            UInt32(_SB_V * 2),
            UInt32(scale_paged_meta.row_stride_elems * 2),
            True,
            0,
        )


@inline(.always)
def _submit_k_rope_tile[
    dtype: DType,
    //,
    head_dim: Int,
    k_rope_dim: Int,
    rope_row_stride_elems: Int,
    kv_is_int8: Bool,
    mx_block: Int,
    kv_ring: Int,
](
    tile_start: Int,
    rows: Int,
    slot: Int,
    thread_id: UInt32,
    K_rm_addr: Array[Int, kv_ring],
    K_rm_i8_addr: Array[Int, kv_ring],
    Ksc_addr: Array[Int, kv_ring],
    k_rope_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    rope_paged_meta: PagedTileMeta,
    k_rope_sc_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    rope_sc_paged_meta: PagedTileMeta,
    mut Kr_handles: Array[UInt32, kv_ring],
    mut Krsc_handles: Array[UInt32, kv_ring],
):
    """Submits one tile's K rope columns (and, on int8, their MXINT8 scales)
    from the paged latent cache into the trailing `k_rope_dim` columns of the
    K ring slot (and scale slot) `slot`. DMA role only.
    """
    comptime E = 1 if kv_is_int8 else size_of[Scalar[dtype]]()
    comptime DK = head_dim - k_rope_dim
    var r_off = _kv_dma_src[True, elem_bytes=E](
        k_rope_ddr.unsafe_bitcast[UInt8](),
        0,
        tile_start,
        rope_row_stride_elems,
        rope_paged_meta,
    )
    var dst = K_rm_i8_addr[slot] if kv_is_int8 else K_rm_addr[slot]
    Kr_handles[slot] = DMAOps.submit_2d_unsafe(
        thread_id,
        r_off,
        Pointer[UInt8, MutUnsafeAnyOrigin](unsafe_from_address=dst + DK * E),
        UInt32(rows),
        UInt32(k_rope_dim * E),
        UInt32(head_dim * E),
        UInt32(rope_row_stride_elems * E),
        True,
        0,
    )
    comptime if kv_is_int8:
        comptime SB = head_dim // mx_block
        var s_off = _kv_dma_src[True, elem_bytes=2](
            k_rope_sc_ddr.unsafe_bitcast[UInt8](),
            0,
            tile_start,
            rope_sc_paged_meta.row_stride_elems,
            rope_sc_paged_meta,
        )
        Krsc_handles[slot] = DMAOps.submit_2d_unsafe(
            thread_id,
            s_off,
            Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=Ksc_addr[slot] + (DK // mx_block) * 2
            ),
            UInt32(rows),
            UInt32((k_rope_dim // mx_block) * 2),
            UInt32(SB * 2),
            UInt32(rope_sc_paged_meta.row_stride_elems * 2),
            True,
            0,
        )


@inline(.always)
def _submit_k_tile[
    dtype: DType,
    //,
    sparse: Bool,
    page_size: Int,
    _BN: Int,
    head_dim: Int,
    k_cols: Int,
    physical: Bool = False,
    two_bases: Bool = False,
](
    thread_id: UInt32,
    kv_ddr: ImmPointer[Scalar[dtype], _],
    dst: MutPointer[UInt8, _],
    src: DMAPointer[UInt8],
    tile_start: Int,
    tile_rows: Int,
    kv_row_stride_elems: Int,
    paged_meta: PagedTileMeta,
) -> UInt32:
    """Submits one fp16 K tile's leading `k_cols` columns into `dst`.

    `src` is the tile's first byte, as `_kv_dma_src_wide` computes it; the
    sparse walk ignores it and gathers from `kv_ddr` through the page table.

    Dense: one 2-D DMA of the contiguous key range at `src`. Sparse:
    key slot `tile_start + r` lands in row `r`, read from logical row
    `paged_meta.sparse_rows[...]` of the paged cache, in the indexer's order;
    a run of slots adjacent in the cache (a selected k-pool's 4 tokens, one
    page) is one descriptor. With `physical` the slots name physical cache
    rows (`block * page_size + offset`), read with no page-table lookup; with
    `two_bases` a row flagged `GATHER_ALT_ROW_FLAG` is a physical row of a
    second cache, the word before the row list holding its byte offset from
    `kv_ddr`.
    Rows past `tile_rows` are not loaded: `_convert` zeroes a partial tile's
    padding rows before the crouton convert, and the score mask drops them."""
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    comptime if sparse:
        comptime assert page_size > 0, "the sparse walk reads a paged cache"
        debug_assert(
            paged_meta.page_size == page_size,
            "sparse_kv page size disagrees with the cache's",
        )
        var alt_delta_bytes = 0
        comptime if two_bases:
            # The word before the row list (see `two_cache_rows`).
            alt_delta_bytes = Int(paged_meta.sparse_rows.unsafe_offset(-1)[])
        var source = GatherSource[
            page_size, physical=physical, two_bases=two_bases
        ](
            base=kv_ddr.unsafe_bitcast[UInt8](),
            row_stride_bytes=kv_row_stride_elems * DT_BYTES,
            page_table=paged_meta.lookup_table_vtcm.unsafe_offset(
                paged_meta.current_b * paged_meta.max_pages_per_seq
            ),
            page_stride_bytes=paged_meta.block_stride_elems * DT_BYTES,
            alt_delta_bytes=alt_delta_bytes,
        )
        return gather_rows[
            _BN,
            k_cols,
            dst_row_stride_elems=head_dim,
            coalesce=True,
            load_tail=False,
        ](
            thread_id,
            source,
            paged_meta.sparse_rows.unsafe_offset(tile_start),
            tile_rows,
            dst.unsafe_bitcast[Scalar[dtype]](),
        )
    else:
        return DMAOps.submit_2d_unsafe(
            thread_id,
            src,
            dst,
            UInt32(tile_rows),
            UInt32(k_cols * DT_BYTES),
            UInt32(head_dim * DT_BYTES),
            UInt32(kv_row_stride_elems * DT_BYTES),
            True,
            0,
        )


@inline(.always)
def _load[
    dtype: DType,
    //,
    head_dim: Int,
    kv_row_stride_elems: Int,
    _BN: Int,
    paged: Bool,
    kv_is_int8: Bool = False,
    # MXINT8 (per-`mx_block` int8) selector. 0 = per-tensor fixed dequant; > 0
    # DMAs a per-(token, head, D/mx_block) absmax scale tile for this tile into
    # the scale ring so `_convert` can do the per-block widen.
    mx_block: Int = 0,
    # MXINT8 only: submit this tile's scale DMAs on the same hoisted schedule as
    # K/V (`kv_prefetch` tiles ahead) instead of submitting and waiting
    # them inline. False keeps the original inline pair for the A/B.
    scale_prefetch: Bool = True,
    debug_qk_only: Bool = False,
    # K/V ring geometry: ring slot count and prefetch distance (pipe depth,
    # a power of two). Defaults are the module constants; the decode HMX kernel
    # sweeps them.
    kv_ring: Int = KV_RING_STAGES,
    kv_prefetch: Int = KV_PREFETCH_STAGES,
    # True = one cache row per token serves as both K and V (MLA absorbed
    # decode): the V descriptor is not issued and the caller aliases the V ring
    # onto the K ring, so both croutons are built from the same bytes.
    kv_shared: Bool = False,
    # V tile width and source row stride. Default to the K geometry; MLA
    # prefill narrows V (192-wide K, 128-wide V).
    v_dim: Int = head_dim,
    v_row_stride_elems: Int = kv_row_stride_elems,
    # Trailing K columns DMA'd from a second, always-paged source (MLA
    # prefill: the rope part of the latent cache, shared by every head) into
    # the same K tile at column `head_dim - k_rope_dim`. 0 = no descriptor.
    k_rope_dim: Int = 0,
    rope_row_stride_elems: Int = 0,
    # Gather each key tile's rows through `paged_meta.sparse_rows` (top-k
    # sparse MLA) instead of DMAing a contiguous key range.
    sparse_kv: Bool = False,
    # Rows per page of the paged KV cache; the sparse walk needs it comptime.
    kv_page_size: Int = 0,
    # Entries per row list when the walk covers a request's union of selected
    # blocks (see `_kv_tile_start`); 0 = dense. A sparse tile is fetched as one
    # copy whose single handle is stored in `K_handles`.
    selected_block_count: Int = 0,
    # The sparse walk's rows are physical cache rows, not logical positions
    # (see `_submit_k_tile`).
    sparse_physical: Bool = False,
    # Physical rows may name a second cache (see `_submit_k_tile`).
    sparse_two_bases: Bool = False,
    # `sparse_kv` with the K tiles copied from VTCM by the convert threads
    # when `kv_resident_on`: no K descriptor to issue or wait on.
    sparse_resident: Bool = False,
    # Deferred-KV mode: `paged_meta`'s map supplies each block's mapped VA
    # (see `_kv_dma_src`). Pointer mode (`MapT` = `NoPageMap`) compiles none
    # of the deferred path.
    MapT: PageMap = NoPageMap,
](
    K_rm_addr: Array[Int, kv_ring],
    V_rm_addr: Array[Int, kv_ring],
    mut K_handles: Array[UInt32, kv_ring],
    mut V_handles: Array[UInt32, kv_ring],
    # MXINT8 scale-DMA handles, one per scale-ring slot. Parallel to
    # K_handles/V_handles; untouched on the fp16 and per-tensor int8 paths.
    mut Ksc_handles: Array[UInt32, kv_ring],
    mut Vsc_handles: Array[UInt32, kv_ring],
    # K rope data / scale DMA handles, parallel to `K_handles`; untouched at
    # k_rope_dim 0.
    mut Kr_handles: Array[UInt32, kv_ring],
    mut Krsc_handles: Array[UInt32, kv_ring],
    k_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    v_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    stage: Int,
    kvi: Int,
    kv_rows: Int,
    kv_len: Int,
    num_kv_tiles: Int,
    thread_id: UInt32,
    paged_meta: PagedTileMeta[MapT],
    kv_rm_producer: QaicPipelineProducer[kv_prefetch, num_consumers=FA_NUM_HVX],
    # int8-KV DMA rings (1 byte/elem). Only read on the `kv_is_int8` path; the
    # hoisted next-tile DMA fills these instead of the fp16 K_rm/V_rm rings.
    K_rm_i8_addr: Array[Int, kv_ring] = Array[Int, kv_ring](fill=Int(0)),
    V_rm_i8_addr: Array[Int, kv_ring] = Array[Int, kv_ring](fill=Int(0)),
    # MXINT8 per-block scale ring (fp16, one tile per KV ring slot) + paged
    # scale bases/strides. Read only on the `mx_block > 0` path: this tile's
    # scales are DMA'd into slot [stage] synchronously (small,
    # correctness-first) before the DMA-complete publish, so `_convert` finds
    # them resident. Parallels the int8 KV ring (same `stage` index, same
    # producer/consumer gate), so no new sync.
    Ksc_addr: Array[Int, kv_ring] = Array[Int, kv_ring](fill=Int(0)),
    Vsc_addr: Array[Int, kv_ring] = Array[Int, kv_ring](fill=Int(0)),
    scale_k_base: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    scale_v_base: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    scale_paged_meta: PagedTileMeta = PagedTileMeta(),
    # Global index of the first live tile. `kvi` is the live-tile ORDINAL so
    # the ring slots stay 0-based; only DDR key offsets take the base back.
    kv_tile_base: Int = 0,
    # K rope source base (column offset folded in) and its paged geometry.
    k_rope_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin] = Pointer[
        Scalar[dtype], MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    rope_paged_meta: PagedTileMeta = PagedTileMeta(),
    # int8 only: the latent cache's MXINT8 scales for the rope columns.
    k_rope_sc_ddr: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    rope_sc_paged_meta: PagedTileMeta = PagedTileMeta(),
    sparse: Pointer[UInt32, MutUnsafeAnyOrigin] = Pointer[
        UInt32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    kv_resident_on: Bool = False,
) where (kv_prefetch == 1 or kv_prefetch.is_power_of_two()):
    """T4-side K/V DMA rendezvous: publish DMA-complete for this tile and
    hoist the next-tile DMA submit.

    DMA-only role -- the caller must gate the call with `if is_dma:` since
    only T4 (HMX/DMA) reaches this in the split-barrier fork (HVX threads
    early-return through the inline dispatch and run their K/V crouton
    convert there). Called once per tile at the top of the tile loop;
    convert->QK ordering is gated per tile by `convert_ready`, not here. Pipe
    wiring:

    - `kv_rm_producer.wait/done` (1P/4C): T4 waits for a free ring slot
      before publishing the DMA-complete K_rm/V_rm[stage]. The 4 HVX
      consumer.done acks (fired after HVX reads K_rm/V_rm in its convert)
      release the slot back to T4.
    """
    comptime D = head_dim
    comptime DV = v_dim
    comptime DK = D - k_rope_dim
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    # KV cache element size, the unit `_kv_dma_src` needs:
    # one byte on the int8 path, `DT_BYTES` on fp16.
    comptime _KV_ELEM_BYTES = 1 if kv_is_int8 else DT_BYTES
    comptime if debug_qk_only:
        _qk_trace[6, msg="[TRACE] T8 ENTERED K/V LOAD\n"]()
    # Arrive -> wait for a free ring slot before publishing the DMA-complete
    # K_rm/V_rm[stage]. `stage = kvi % kv_ring` (caller-computed) owns
    # slot indexing; the pipe is a synchronization primitive, not a slot
    # allocator.
    _ = kv_rm_producer.wait()
    var k_dma = True
    comptime if sparse_resident:
        k_dma = not kv_resident_on
    if kv_rows > 0 and k_dma:
        _ = qshim_udma_wait(K_handles[stage])
        comptime if k_rope_dim > 0:
            _ = qshim_udma_wait(Kr_handles[stage])
            comptime if kv_is_int8:
                _ = qshim_udma_wait(Krsc_handles[stage])
        comptime if debug_qk_only:
            _qk_trace[7, msg="[TRACE] T8 K DMA WAIT RETURNED\n"]()
        comptime if not kv_shared and selected_block_count == 0:
            _ = qshim_udma_wait(V_handles[stage])
            comptime if debug_qk_only:
                _qk_trace[8, msg="[TRACE] T8 V DMA WAIT RETURNED\n"]()
        # MXINT8: this tile's per-token K/V scales must be resident before the
        # DMA-complete publish below, so `_convert` reads a filled tile. On the
        # prefetch path they were submitted `kv_prefetch` tiles ago
        # alongside K/V, leaving only the wait here; the descriptors then
        # overlap the transfer they precede instead of the stall. The `else`
        # arm keeps the original inline submit-then-wait pair.
        comptime if mx_block > 0:
            comptime if not scale_prefetch:
                _submit_kv_scale_tile[
                    head_dim,
                    mx_block,
                    paged,
                    kv_ring=kv_ring,
                    kv_shared=kv_shared,
                    k_rope_dim=k_rope_dim,
                    v_dim=v_dim,
                ](
                    _kv_tile_start[selected_block_count, _BN](
                        kv_tile_base + kvi, sparse
                    ),
                    kv_rows,
                    stage,
                    thread_id,
                    Ksc_addr,
                    Vsc_addr,
                    scale_k_base,
                    scale_v_base,
                    scale_paged_meta,
                    Ksc_handles,
                    Vsc_handles,
                )
            _ = qshim_udma_wait(Ksc_handles[stage])
            comptime if not kv_shared:
                _ = qshim_udma_wait(Vsc_handles[stage])
    kv_rm_producer.done()

    # HOISTED next-tile DMA submission. Runs on T4 concurrently with HVX
    # zero-pad + convert. Safe because kv_ring=4 > kv_prefetch=2:
    # this iter reads K_rm[stage]; the DMA writes K_rm[next_stage] where
    # next_stage = (K + 2) % 4 != stage.
    var hoist_next_kvi = kvi + kv_prefetch
    if hoist_next_kvi < num_kv_tiles:
        var hoist_next_stage = hoist_next_kvi % kv_ring
        var hoist_next_start = _kv_tile_start[selected_block_count, _BN](
            kv_tile_base + hoist_next_kvi, sparse
        )
        var hoist_next_rows = _BN
        if hoist_next_start + hoist_next_rows > kv_len:
            hoist_next_rows = kv_len - hoist_next_start
        if hoist_next_rows > 0:
            var h_src = _kv_dma_src_wide[paged, elem_bytes=_KV_ELEM_BYTES](
                k_head_ddr.unsafe_bitcast[UInt8](),
                paged_meta.k_base_off_bytes,
                hoist_next_start,
                kv_row_stride_elems,
                paged_meta,
            )
            var hv_src = _kv_dma_src_wide[paged, elem_bytes=_KV_ELEM_BYTES](
                v_head_ddr.unsafe_bitcast[UInt8](),
                paged_meta.v_base_off_bytes,
                hoist_next_start,
                v_row_stride_elems,
                paged_meta,
            )
            comptime if selected_block_count > 0:
                var hk_dst: Pointer[UInt8, MutUnsafeAnyOrigin]
                var hv_dst: Pointer[UInt8, MutUnsafeAnyOrigin]
                comptime if kv_is_int8:
                    hk_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=K_rm_i8_addr[hoist_next_stage]
                    )
                    hv_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=V_rm_i8_addr[hoist_next_stage]
                    )
                else:
                    hk_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=K_rm_addr[hoist_next_stage]
                    )
                    hv_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=V_rm_addr[hoist_next_stage]
                    )
                K_handles[hoist_next_stage] = _submit_kv_tile_sparse[
                    DK * _KV_ELEM_BYTES,
                    D * _KV_ELEM_BYTES,
                    kv_row_stride_elems * _KV_ELEM_BYTES,
                    DV * _KV_ELEM_BYTES,
                    DV * _KV_ELEM_BYTES,
                    v_row_stride_elems * _KV_ELEM_BYTES,
                    kv_shared,
                ](
                    thread_id,
                    h_src,
                    hk_dst,
                    hv_src,
                    hv_dst,
                    hoist_next_rows,
                )
            elif kv_is_int8:
                # int8 source (1 byte/elem): `k_head_ddr` carries the int8-
                # correct byte base (launcher-formed). DMA int8 into the int8
                # ring; the HVX convert widens it.
                var hk_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=K_rm_i8_addr[hoist_next_stage]
                )
                var hv_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=V_rm_i8_addr[hoist_next_stage]
                )
                K_handles[hoist_next_stage] = DMAOps.submit_2d_unsafe(
                    thread_id,
                    h_src,
                    hk_dst,
                    UInt32(hoist_next_rows),
                    UInt32(DK * 1),
                    UInt32(D * 1),
                    UInt32(kv_row_stride_elems * 1),
                    True,
                    0,
                )
                comptime if not kv_shared:
                    V_handles[hoist_next_stage] = DMAOps.submit_2d_unsafe(
                        thread_id,
                        hv_src,
                        hv_dst,
                        UInt32(hoist_next_rows),
                        UInt32(DV * 1),
                        UInt32(DV * 1),
                        UInt32(v_row_stride_elems * 1),
                        True,
                        0,
                    )
            else:
                var hk_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=K_rm_addr[hoist_next_stage]
                )
                var hv_dst = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=V_rm_addr[hoist_next_stage]
                )
                var k_dma = True
                comptime if sparse_resident:
                    k_dma = not kv_resident_on
                if k_dma:
                    K_handles[hoist_next_stage] = _submit_k_tile[
                        sparse_kv,
                        kv_page_size,
                        _BN,
                        D,
                        DK,
                        sparse_physical,
                        sparse_two_bases,
                    ](
                        thread_id,
                        k_head_ddr,
                        hk_dst,
                        h_src,
                        hoist_next_start,
                        hoist_next_rows,
                        kv_row_stride_elems,
                        paged_meta,
                    )
                comptime if not kv_shared:
                    V_handles[hoist_next_stage] = DMAOps.submit_2d_unsafe(
                        thread_id,
                        hv_src,
                        hv_dst,
                        UInt32(hoist_next_rows),
                        UInt32(DV * DT_BYTES),
                        UInt32(DV * DT_BYTES),
                        UInt32(v_row_stride_elems * DT_BYTES),
                        True,
                        0,
                    )
            comptime if k_rope_dim > 0:
                _submit_k_rope_tile[
                    head_dim,
                    k_rope_dim,
                    rope_row_stride_elems,
                    kv_is_int8,
                    mx_block,
                    kv_ring,
                ](
                    hoist_next_start,
                    hoist_next_rows,
                    hoist_next_stage,
                    thread_id,
                    K_rm_addr,
                    K_rm_i8_addr,
                    Ksc_addr,
                    k_rope_ddr,
                    rope_paged_meta,
                    k_rope_sc_ddr,
                    rope_sc_paged_meta,
                    Kr_handles,
                    Krsc_handles,
                )
            # MXINT8 scale tiles ride the same hoist. The scale slot is the KV
            # slot, and `_convert` reads both between the same
            # `kv_rm_consumer` wait/done pair, so the K/V ring's WAR argument
            # (kv_ring=4 > kv_prefetch=2, slot freed by the acks
            # this iter's `wait()` already collected) covers the scales too.
            comptime if mx_block > 0 and scale_prefetch:
                _submit_kv_scale_tile[
                    head_dim,
                    mx_block,
                    paged,
                    kv_ring=kv_ring,
                    kv_shared=kv_shared,
                    k_rope_dim=k_rope_dim,
                    v_dim=v_dim,
                ](
                    hoist_next_start,
                    hoist_next_rows,
                    hoist_next_stage,
                    thread_id,
                    Ksc_addr,
                    Vsc_addr,
                    scale_k_base,
                    scale_v_base,
                    scale_paged_meta,
                    Ksc_handles,
                    Vsc_handles,
                )


@inline(.always)
def _convert[
    dtype: DType,
    head_dim: Int,
    _BN: Int,
    instrumented: Bool,
    kv_is_int8: Bool = False,
    # One latent row serving as K and V (caller aliases the int8 and fp16 V
    # rings to K's and the V scale tile to K's): the two-step widen runs once,
    # the fused builders still emit the two crouton forms.
    kv_shared: Bool = False,
    # int8 A/B knobs, defaults = shipped: hoist the per-token scale vector in
    # the fused builders; declare the provable int8 row alignment.
    int8_sc_hoist: Bool = True,
    int8_aligned_loads: Bool = True,
    # `int8_fused=False` forces the two-step widen + pack; `int8_own_pack`
    # packs its fp16 with the comptime-address twins instead of the SDK
    # converters. `int8_shared_builder` (the shipped path under `kv_shared`)
    # reads the row once, widens and scales it once and feeds both crouton
    # networks, so it is faster than the two fused builders, which widen it
    # twice.
    int8_fused: Bool = True,
    int8_own_pack: Bool = False,
    int8_shared_builder: Bool = True,
    # MXINT8 (per-`mx_block` int8) selector. 0 = per-tensor `int8_dequant`; > 0
    # widens each int8 row-slice with a per-(row, D/mx_block) absmax scale read
    # from this tile's `Ksc`/`Vsc` scale tiles (DMA'd by `_load`).
    mx_block: Int = 0,
    # PER-HEAD int8: takes the per-tensor two-step widen (mx_block == 0) but
    # with DISTINCT K/V deqs (`int8_dequant` = K, `int8_deq_v` = V) so a
    # per-kv-head constant scale folds in via the widen -- rank-0 column
    # scaling, no per- element cost, no scaled-MMA.  Never touches FUSE /
    # qaic_sync.
    kv_is_perhead_int8: Bool = False,
    # PER-CHANNEL int8: also the two-step widen (mx_block == 0), but with a
    # PER-CHANNEL deq D-vector per K/V (`perchan_k`/`perchan_v`) instead of a
    # scalar -- `_widen_i8_to_f16_perchan` multiplies each channel by its own
    # frozen scale.  Never touches FUSE / qaic_sync (mx_block == 0 => not
    # fused).
    kv_is_perchan_int8: Bool = False,
    debug_qk_only: Bool = False,
    kv_ring: Int = KV_RING_STAGES,
    kv_prefetch: Int = KV_PREFETCH_STAGES,
    # V tile width (see `_load`); int8 keeps K and V the same width.
    v_dim: Int = head_dim,
](
    K_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    V_rm: Pointer[UInt8, MutUnsafeAnyOrigin],
    K_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    V_cr: Pointer[UInt8, MutUnsafeAnyOrigin],
    kv_rows: Int,
    kvi: Int,
    team_tid: UInt32,
    k_wt: QAicHMXDims,
    v_wt: QAicHMXDims,
    cvt_syncpoint: Pointer[Int32, MutUnsafeUntrackedOrigin],
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
    kv_rm_consumer: QaicPipelineConsumer[kv_prefetch, num_consumers=FA_NUM_HVX],
    # int8-KV: this tile's int8 DMA rings + per-tensor dequant. Read only on the
    # `kv_is_int8` path (widen int8 -> the fp16 K_rm/V_rm below); dangling/1.0
    # otherwise.
    K_rm_i8: Pointer[UInt8, MutUnsafeAnyOrigin] = Pointer[
        UInt8, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    V_rm_i8: Pointer[UInt8, MutUnsafeAnyOrigin] = Pointer[
        UInt8, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    int8_dequant: Float32 = 1.0,
    # PER-HEAD int8: the V deq (K uses `int8_dequant`).  Ignored unless
    # `kv_is_perhead_int8`; keeps the per-tensor path (K==V deq) byte-identical.
    int8_deq_v: Float32 = 1.0,
    # MXINT8 per-block scale tiles for this tile (fp16, `_BN` rows x
    # D/mx_block). Read only on the `mx_block > 0` path; dangling otherwise.
    Ksc: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    Vsc: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # PER-CHANNEL int8: this kv-head's FROZEN per-channel deq D-vectors (fp16,
    # `head_dim` each), resident in VTCM. Read only on the `kv_is_perchan_int8`
    # path; dangling otherwise.
    perchan_k: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    perchan_v: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
) where (kv_prefetch == 1 or kv_prefetch.is_power_of_two()):
    """HVX-side K/V row-major -> crouton convert.

    HVX-only role -- callers must guard with `if is_hvx:`. Body is
    unconditional; every HVX thread runs the full sequence. Called once per
    tile at the top of the tile loop; `K_cr`/`V_cr` point at this tile's slot
    in the chunk-resident CR buffer. The CR-slot reservation (double-buffer WAR
    gate) is the caller's per-chunk `chunk_ready` handoff; the convert->QK
    ready signal is the caller's per-tile `convert_ready`. Pipe wiring:

    - `kv_rm_consumer.wait()` at entry: wait for T4's DMA-complete signal on
      the current KV ring slot. `done()` at tail: HVX has read K_rm/V_rm; T4
      can DMA into this slot on a later iter.
    - An all-HVX barrier (`qaic_sync` on `cvt_syncpoint`) synchronizes
      the HVX threads before the crouton convert op. The HMX/DMA role does NOT
      participate.

    int8-KV two-step (`else` path -- per-tensor int8, or mxblock with
    `D % 128 != 0`): after the DMA-complete wait and BEFORE the all-HVX
    rendezvous, each HVX thread widens its own row-slice of the int8 ring
    (`K_rm_i8`/`V_rm_i8`, sign-extend + int16->fp16 + dequant) into its slice of
    the fp16 K_rm/V_rm rings, so the zero-pad + crouton convert + all downstream
    compute is byte-identical to the fp16 path. The widen writes garbage for
    partial-tile padding rows, which the existing zero-pad below then clears; it
    is a per-thread disjoint slice so no new sync is needed (the existing
    `qaic_sync` fences all widens before any crouton read).

    MXINT8 aligned fused path (`FUSE_INT8_CROUTON`): the per-block-32 widen is
    folded directly into the crouton shuffle/transpose network for both K
    (`_cm_i8_to_crouton_mxblock`) and V (`_rm_i8_to_crouton_mxblock`), skipping
    the K_rm/V_rm round-trip and the zero-pad. The per-tile `qaic_sync` is
    KEPT (repurposed from a K_rm/V_rm data fence -- unneeded here -- to the
    `kv_rm` ring's per-tile all-HVX lockstep; see the branch comment).
    Bit-identical to the two-step by construction (same widen+scale math,
    relocated before the shuffle/transpose).
    """
    comptime D = head_dim
    comptime DV = v_dim
    comptime assert (
        v_dim == head_dim
        or not kv_is_int8
        or (mx_block > 0 and int8_fused and not kv_shared)
    ), "a V width narrower than K is wired for fp16 and fused MXINT8 KV only"
    comptime hvx_w: Int = 32
    comptime num_hvx_threads = FA_NUM_HVX
    comptime d_col_vecs = D // hvx_w
    comptime dv_col_vecs = DV // hvx_w

    _ = kv_rm_consumer.wait()

    comptime if instrumented:
        if team_tid == 0:
            tile_ts_buf.unsafe_offset(kvi * 16 + 1)[] = read_cycle_counter()

    # Prod MXINT8 path: fuse the int8 -> fp16 per-block widen INTO the
    # crouton pack for both K and V (no separate K_rm/V_rm widen pass).
    # Bit-identical to the two-step (the `else` below) by construction. Any
    # 64-lane head dim qualifies (the builders take a 64-column row tail);
    # per-tensor int8 (`mx_block == 0`) and fp16 keep the two-step.
    comptime FUSE_INT8_CROUTON = (
        kv_is_int8 and mx_block > 0 and (D % 64 == 0) and int8_fused
    )

    comptime if FUSE_INT8_CROUTON:
        # K_rm/V_rm are unused here, so there is no zero-pad (the builders widen
        # partial-tile tokens to 0.0, bit-exact vs the fp16 zero-pad) and no
        # cross-thread K_rm/V_rm data fence: each HVX thread reads only its own
        # int8 tokens and writes only its own crouton output (V) / lane-window
        # (K).
        #
        # The per-tile `qaic_sync` is STILL required, in its OTHER role: the
        # per-tile all-HVX lockstep the `kv_rm` ring's multi-consumer
        # shared-counter accounting depends on. `kv_rm_consumer` is
        # `num_consumers=FA_NUM_HVX`; the wait()/done() pair bracketing this
        # convert is exact ONLY while all HVX threads co-process the SAME tile
        # within ring depth (kv_prefetch=2). Drop it and the threads
        # drift across a chunk's tiles; once drift exceeds the ring depth a
        # fast thread's done()
        # releases a kv_rm slot that a slow thread (or T4's next int8 DMA) then
        # reuses while another thread still needs this tile's int8 data ->
        # nondeterministic wrong crouton -> wrong logits. Same invariant as the
        # compute pipes (the per-tile `qaic_sync` atop the compute step)
        # and the two-step `else` path below; only the K_rm/V_rm data-fence role
        # is dropped on the fused path, not the ring-lockstep role.
        qaic_sync_threads[long_pause=True](cvt_syncpoint, Int32(FA_NUM_HVX))
        comptime if kv_shared and int8_shared_builder:
            _kvshared_i8_to_croutons_mxblock[
                D=D,
                BS=mx_block,
                sc_hoist=int8_sc_hoist,
                aligned_loads=int8_aligned_loads,
                _BN=_BN,
            ](K_cr, V_cr, K_rm_i8, Ksc, kv_rows, team_tid)
        else:
            _cm_i8_to_crouton_mxblock[
                D=D,
                BS=mx_block,
                sc_hoist=int8_sc_hoist,
                aligned_loads=int8_aligned_loads,
                _BN=_BN,
            ](K_cr, K_rm_i8, Ksc, kv_rows, team_tid)
            _rm_i8_to_crouton_mxblock[
                D=DV,
                BS=mx_block,
                sc_hoist=int8_sc_hoist,
                aligned_loads=int8_aligned_loads,
                _BN=_BN,
            ](V_cr, V_rm_i8, Vsc, kv_rows, team_tid)
    else:
        # int8 -> fp16 widen (this HVX thread's row-slice), dequant folded in,
        # into the same fp16 K_rm/V_rm rings the fp16 path DMAs into. Before the
        # zero-pad so padding rows (widened from stale int8) get cleared, and
        # before the `qaic_sync` so all slices are visible to every thread's
        # crouton read.
        comptime if kv_is_int8:
            comptime rows_per_hvx = _BN // num_hvx_threads
            var wr0 = Int(team_tid) * rows_per_hvx
            comptime if mx_block > 0:
                # MXINT8: per-(row, D/mx_block) absmax scale from this tile's
                # scale tiles (row r's block b == Ksc[r*(D/mx_block)+b]). This
                # thread owns rows [wr0, wr0+rows_per_hvx); index at row wr0.
                comptime _SB_C = D // mx_block
                _widen_i8_to_f16_mxblock[
                    D=D, BS=mx_block, aligned_loads=int8_aligned_loads
                ](
                    K_rm.unsafe_bitcast[Float16]().unsafe_offset(wr0 * D),
                    K_rm_i8.unsafe_offset(wr0 * D),
                    Ksc.unsafe_offset(wr0 * _SB_C),
                    rows_per_hvx,
                )
                comptime if not kv_shared:
                    _widen_i8_to_f16_mxblock[
                        D=D, BS=mx_block, aligned_loads=int8_aligned_loads
                    ](
                        V_rm.unsafe_bitcast[Float16]().unsafe_offset(wr0 * D),
                        V_rm_i8.unsafe_offset(wr0 * D),
                        Vsc.unsafe_offset(wr0 * _SB_C),
                        rows_per_hvx,
                    )
            elif kv_is_perchan_int8:
                # PER-CHANNEL: widen this thread's rows with the kv-head's
                # FROZEN per-channel deq D-vector (`perchan_k`/`perchan_v`, one
                # fp16 per channel, constant across rows).  Same two-step
                # round-trip as per-tensor/per-head, just a per-channel scale
                # instead of a scalar broadcast; the downstream zero-pad +
                # crouton convert is byte-identical to fp16.
                _widen_i8_to_f16_perchan[D=D](
                    K_rm, K_rm_i8, wr0 * D, rows_per_hvx * D, perchan_k
                )
                _widen_i8_to_f16_perchan[D=D](
                    V_rm, V_rm_i8, wr0 * D, rows_per_hvx * D, perchan_v
                )
            else:
                # Per-tensor: K and V share `int8_dequant` (byte-identical to
                # before).  PER-HEAD: V takes its own `int8_deq_v` -- a rank-0
                # broadcast-scalar swap (per-kv-head column scaling of the whole
                # tile), reusing the proven per-tensor widen fold.
                var deq_k = SIMD[.float16, 64](Float16(int8_dequant))
                var deq_v = deq_k
                comptime if kv_is_perhead_int8:
                    deq_v = SIMD[.float16, 64](Float16(int8_deq_v))
                _widen_i8_to_f16_deq(
                    K_rm, K_rm_i8, wr0 * D, rows_per_hvx * D, deq_k
                )
                _widen_i8_to_f16_deq(
                    V_rm, V_rm_i8, wr0 * D, rows_per_hvx * D, deq_v
                )

        # Zero-pad partial-tile K/V rows (this HVX thread's share).
        if kv_rows < _BN:
            var rpt = _BN // num_hvx_threads
            var r0 = Int(team_tid) * rpt
            var r1 = r0 + rpt
            var zero_vec = SIMD[dtype, hvx_w](0)
            var k_rm_p = K_rm.unsafe_bitcast[Scalar[dtype]]()
            var v_rm_p = V_rm.unsafe_bitcast[Scalar[dtype]]()
            for r in range(r0, r1):
                if r >= kv_rows:
                    comptime for cv in range(d_col_vecs):
                        k_rm_p.unsafe_store[width=hvx_w](
                            r * D + cv * hvx_w, zero_vec
                        )
                        comptime if cv < dv_col_vecs:
                            v_rm_p.unsafe_store[width=hvx_w](
                                r * DV + cv * hvx_w, zero_vec
                            )

        # Pre-convert rendezvous: all-HVX barrier (HMX/DMA role not present).
        # The chunk's CR slot was already reserved by the caller's per-chunk
        # `chunk_ready_producer.wait()` before the chunk's tile loop started.
        qaic_sync_threads[long_pause=True](cvt_syncpoint, Int32(FA_NUM_HVX))

        comptime if not kv_is_int8 or int8_own_pack:
            # Our own builders shard across FA_NUM_HVX by construction, so
            # there is no shard replication to walk.
            _cm_f16_to_crouton[D=D, _BN=_BN](K_cr, K_rm, kv_rows, team_tid)
            _rm_f16_to_crouton[D=DV, _BN=_BN](V_cr, V_rm, kv_rows, team_tid)
        else:
            # The converters shard across the arch's NATIVE HVX unit count
            # and each call serves only shard `eff_tid`; with FA_NUM_HVX threads
            # in the convert team the upper shards would never be written
            # (half-filled tile on aic200). Each thread issues the convert once
            # per shard it must cover: ids t, t + FA_NUM_HVX, ... (exactly one
            # iteration on aic100). Only the convert team enters, so do NOT
            # widen the caller's guard past a team.
            if team_tid < UInt32(FA_NUM_CROUTON_HVX):
                comptime for rep in range(FA_CONVERT_REPLICATION):
                    var eff_tid = Int32(Int(team_tid) + rep * FA_NUM_HVX)
                    _ = hmx_cm_matmul_rhs_to_crouton_16b(
                        K_cr,
                        K_rm,
                        Pointer(to=k_wt).unsafe_bitcast[UInt8](),
                        eff_tid,
                    )
                    _ = hmx_rm_matmul_rhs_to_crouton_16b(
                        V_cr,
                        V_rm,
                        Pointer(to=v_wt).unsafe_bitcast[UInt8](),
                        eff_tid,
                    )

    # K_rm / V_rm read done; ack kv_rm.
    kv_rm_consumer.done()

    comptime if instrumented:
        if team_tid == 0:
            tile_ts_buf.unsafe_offset(kvi * 16 + 2)[] = read_cycle_counter()


@inline(.never)
def _m32_croutonize_q[
    dtype: DType,
    D: Int,
](
    Q_cr: MutPointer[UInt8, _],
    Q_rm: ImmPointer[UInt8, _],
    q_rows: Int,
    thread_id: UInt32,
):
    """Thin team-sized wrapper over the shared 32-wide-tail-capable Q pack."""
    _q_rm_to_crouton_impl[dtype, D, BM, FA_NUM_HVX](
        Q_cr, Q_rm, q_rows, thread_id
    )


@inline(.always)
def _prologue_cvt[
    dtype: DType,
    //,
    head_dim: Int,
    N_Q: Int,
    debug_qk_only: Bool = False,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    q_rows_arr: Array[Int, N_Q],
    team_tid: UInt32,
    q_flat: QAicHMXDims,
    q_cr_dims: QAicHMXDims,
    q_dma_done_consumer: QaicPipelineConsumer[1, num_consumers=FA_NUM_HVX],
    q_cr_ready_producer: QaicPipelineProducer[1, num_producers=FA_NUM_HVX],
):
    """Team-A prologue: Q crouton convert (Q_rm -> Q_cr; M-aware for partial
    tiles).

    Convert-team role -- callers must guard with `if is_cvt:`. Pipes:

    - `q_dma_done_consumer.wait()` at start of the convert: wait for T4's Q
      DMA (Q_rm ready). `done()` after convert reads Q_rm.
    - `q_cr_ready_producer.wait()` before the convert write: reserve Q_cr
      buffer. `done()` after all 4 Team-A threads finish their share of the
      convert -- T4's HMX-QK sequence gates on this.

    The `rs`/`O_acc` init that used to live here moved to `_prologue_sfm` and
    `_o_acc_init_sfm`:
    those buffers are owned by the softmax team, and their no-barrier
    init->write->read chain only holds while the thread that inits a
    (head, row) is the one that later runs softmax on it.
    """
    comptime D = head_dim

    # ---- Q row-major -> crouton convert ----
    # Every tile takes the M-aware pack: it converts only the real row-pairs
    # (byte-identical to the generic pack of a zero-padded Q_rm) and leaves
    # the dead crouton region untouched -- don't-care, see
    # `_m32_croutonize_q` for the containment argument. Dead Q_rm rows are
    # never read, so Q_rm needs no zero-pad.
    _ = q_dma_done_consumer.wait()
    _ = q_cr_ready_producer.wait()
    comptime for q in range(N_Q):
        var qr = q_rows_arr[q]
        var Q_rm_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].Q_rm
        )
        var Q_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].Q_cr
        )
        # aic200: `hmx_rm_matmul_lhs_to_crouton_16b` shards over all 8 native
        # HVX threads, so a 4-thread team leaves half the Q crouton unwritten.
        # `_m32_croutonize_q` covers all D//32 channel dtiles across the 4 team
        # threads, so always use it.
        _m32_croutonize_q[dtype, D](Q_cr_q, Q_rm_q, qr, team_tid)
    q_cr_ready_producer.done()
    q_dma_done_consumer.done()


@inline(.always)
def _prologue_sfm[
    dtype: DType,
    //,
    head_dim: Int,
    N_Q: Int,
](q_ctx: Array[FAPerQContext[dtype], N_Q], team_tid: UInt32,):
    """Team-B prologue: `rs` init.

    Softmax-team role -- callers must guard with `if is_sfm:`.

    `rs` is Team-B-private, so it needs no cross-team gate and is inited here,
    before the tile loop. The `O_acc_cr` zero-fill does NOT live here:
    `O_acc_cr` is the one buffer the two teams share (Team B finalizes it, Team
    A converts it to row-major), so the fill is a WAR hazard against Team A's
    read of the PREVIOUS work-item's output and must sit behind the
    `o_acc_ready` acquire. Taking that acquire ahead of the loads closes a
    three-role cycle -- Team A cannot finish its converts (it needs T8's
    `_load`), T8 cannot leave the previous chunk's compute (it needs Team B's
    softmax), so no role reaches `_convert_to_rm` to release the slot. Both
    the acquire and the fill therefore moved to `_o_acc_init_sfm`, called at
    the first tile's compute step, after its load, and before
    `_deferred_phase_c` -- the first `O_acc` toucher.
    """
    comptime State = OnlineState[FA_STATE_DTYPE, 1]
    comptime num_hvx_threads = FA_NUM_SFM_HVX

    # ---- rs init ----
    # Head+pair partition (matches _softmax / _deferred_phase_c /
    # _finalize_hvx): thread owns spatial-pairs sp = sp0, sp0+nhvx, ... of head
    # q, so rs for a given (head, row) is inited, written, and read by the
    # SAME HVX thread -- program order carries the ordering with no cross-thread
    # barrier, exactly as the legacy contiguous M-row band did. Every owned pair
    # is staged (incl. padding rows) so the full rs buffer is init'd as
    # before, just distributed by head instead of by row.
    comptime for q in range(N_Q):
        var rs_q = q_ctx[q].rs
        var sp0 = _hp_first_owned_pair(team_tid, q, num_hvx_threads)
        for sp in range(sp0, BM // 2, num_hvx_threads):
            rs_q.unsafe_offset(2 * sp)[] = State()
            rs_q.unsafe_offset(2 * sp + 1)[] = State()


# Kept out of line: inlined, LLVM hoists the zero vector to the caller's
# function scope, so the HMX/DMA thread executes it too. On an arch where the
# HVX threads hold every HVX context, that thread then stalls forever.
@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _o_acc_fill_sfm[
    dtype: DType,
    //,
    head_dim: Int,
    N_Q: Int,
](q_ctx: Array[FAPerQContext[dtype], N_Q], team_tid: UInt32,):
    """Zero-fills this thread's owned `O_acc_cr` rows.

    Same head+pair partition as `_prologue_sfm` / `_softmax` / `_finalize_hvx` /
    `_convert_to_rm`, so the thread that zeroes a (head, row) is the one that
    later accumulates and normalizes it. Padding rows are staged too, so the
    full buffer is init'd. Callers guard with `if is_sfm:`.
    """
    comptime D = head_dim
    comptime hvx_w: Int = 32
    comptime num_hvx_threads = FA_NUM_SFM_HVX
    comptime d_col_vecs = D // hvx_w
    comptime ACC = FA_O_ACC_DTYPE

    comptime for q in range(N_Q):
        var O_acc_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].O_acc_cr
        )
        var zero_pair = SIMD[ACC, 2 * hvx_w](0)
        var o_acc_p = O_acc_cr_q.unsafe_bitcast[Scalar[ACC]]()
        var sp0 = _hp_first_owned_pair(team_tid, q, num_hvx_threads)
        for sp in range(sp0, BM // 2, num_hvx_threads):
            comptime for cv in range(d_col_vecs):
                o_acc_p.unsafe_store[
                    width=2 * hvx_w, alignment=HVX_VECTOR_SIZE
                ](_crouton_pair_offset[D](2 * sp, cv), zero_pair)


@inline(.always)
def _o_acc_init_sfm[
    dtype: DType,
    //,
    head_dim: Int,
    N_Q: Int,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    team_tid: UInt32,
    o_acc_ready_producer: QaicPipelineProducer[
        1, num_producers=FA_NUM_SFM_HVX, num_consumers=FA_NUM_HVX
    ],
):
    """Team-B `O_acc_cr` WAR acquire + zero-fill (disjoint-team path).

    Softmax-team role -- callers must guard with `if is_sfm:`, and must call it
    exactly ONCE per work-item, at the first tile's compute step and before
    `_deferred_phase_c` (see `_prologue_sfm` for why not earlier). The paired
    `done()` fires after `_finalize_hvx` in the epilogue, so every work-item
    must reach this call -- including the `num_kv_tiles == 0` case, which has
    no chunks.
    """
    _ = o_acc_ready_producer.wait()
    _o_acc_fill_sfm[head_dim, N_Q](q_ctx, team_tid)


@inline(.always)
def _fold_two_tiles[
    dtype: DType, //, D: Int
](
    o_acc_p: Pointer[Scalar[FA_O_ACC_DTYPE], MutUnsafeAnyOrigin],
    pv_first_p: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    pv_second_p: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    corr_first_p: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    corr_second_p: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    even_row: Int,
    one: SIMD[dtype, 64],
):
    """`O_acc = ((O_acc + PV_first) * c_first + PV_second) * c_second` for the
    row pair at `even_row`, `c_*` read from the two correction buffers.

    Lazy-rescale skip: a factor whose two rows both held their max (corr == 1,
    set by the softmax lazy gate or by its all-masked early-out) is not
    multiplied. Pair granularity is forced by the width=64 crouton pair
    layout: a mixed pair multiplies both rows. The test reads the corr bit
    pattern through an integer alias, so it costs no scalar fp16 convert call.
    """
    comptime assert (
        size_of[Scalar[dtype]]() == 2
    ), "corr bit-pattern compare assumes a 16-bit dtype"
    comptime CORR_ONE_BITS = bitcast[.uint16](Scalar[dtype](1))
    comptime ACC = FA_O_ACC_DTYPE
    var first_bits = corr_first_p.unsafe_bitcast[UInt16]()
    var second_bits = corr_second_p.unsafe_bitcast[UInt16]()
    var scale_first = not (
        first_bits.unsafe_offset(even_row)[] == CORR_ONE_BITS
        and first_bits.unsafe_offset(even_row + 1)[] == CORR_ONE_BITS
    )
    var scale_second = not (
        second_bits.unsafe_offset(even_row)[] == CORR_ONE_BITS
        and second_bits.unsafe_offset(even_row + 1)[] == CORR_ONE_BITS
    )
    var c_first_ev = SIMD[ACC, 32](1)
    var c_first_od = SIMD[ACC, 32](1)
    var c_second_ev = SIMD[ACC, 32](1)
    var c_second_od = SIMD[ACC, 32](1)
    if scale_first:
        c_first_ev = SIMD[ACC, 32](
            corr_first_p.unsafe_offset(even_row)[].cast[ACC]()
        )
        c_first_od = SIMD[ACC, 32](
            corr_first_p.unsafe_offset(even_row + 1)[].cast[ACC]()
        )
    if scale_second:
        c_second_ev = SIMD[ACC, 32](
            corr_second_p.unsafe_offset(even_row)[].cast[ACC]()
        )
        c_second_od = SIMD[ACC, 32](
            corr_second_p.unsafe_offset(even_row + 1)[].cast[ACC]()
        )
    if scale_first:
        if scale_second:
            _o_acc_update_two_tiles[D, scale_first=True, scale_second=True](
                o_acc_p,
                pv_first_p,
                pv_second_p,
                even_row,
                one,
                c_first_ev,
                c_first_od,
                c_second_ev,
                c_second_od,
            )
        else:
            _o_acc_update_two_tiles[D, scale_first=True, scale_second=False](
                o_acc_p,
                pv_first_p,
                pv_second_p,
                even_row,
                one,
                c_first_ev,
                c_first_od,
                c_second_ev,
                c_second_od,
            )
    elif scale_second:
        _o_acc_update_two_tiles[D, scale_first=False, scale_second=True](
            o_acc_p,
            pv_first_p,
            pv_second_p,
            even_row,
            one,
            c_first_ev,
            c_first_od,
            c_second_ev,
            c_second_od,
        )
    else:
        _o_acc_update_two_tiles[D, scale_first=False, scale_second=False](
            o_acc_p,
            pv_first_p,
            pv_second_p,
            even_row,
            one,
            c_first_ev,
            c_first_od,
            c_second_ev,
            c_second_od,
        )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _fold_two_tiles_head[
    dtype: DType, //, D: Int
](
    o_acc_p: Pointer[Scalar[FA_O_ACC_DTYPE], MutUnsafeAnyOrigin],
    pv_first_p: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    pv_second_p: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    corr_p: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    first_pair: Int,
    n_rows: Int,
):
    """`_fold_two_tiles` over this thread's row pairs of one packed head, with
    `c_first` from the stash after `corr` and `c_second` from `corr`.

    Pairs are `first_pair, first_pair + FA_NUM_SFM_HVX, ...` below `n_rows`
    (the head+pair partition of `_hp_first_owned_pair`). Out of line, so the
    four corr-skip variants exist once per head size rather than once per
    packed head in each caller: inlined, they multiplied the phase-C code
    size by four.
    """
    var one = _o_acc_one[dtype]()
    for sp in range(first_pair, BM // 2, FA_NUM_SFM_HVX):
        if 2 * sp >= n_rows:
            break
        _fold_two_tiles[D](
            o_acc_p,
            pv_first_p,
            pv_second_p,
            corr_p.unsafe_offset(BM),
            corr_p,
            2 * sp,
            one,
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _deferred_phase_c[
    dtype: DType,
    //,
    head_dim: Int,
    N_Q: Int,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    kvi: Int,
    q_rows_arr: Array[Int, N_Q],
    team_tid: UInt32,
    pv_done_consumer: QaicPipelineConsumer[
        PV_STAGES, num_consumers=FA_NUM_SFM_HVX
    ],
):
    """HVX deferred Phase-C, folding PV into O_acc two K/V tiles at a time.

    Step `kvi` owns PV[kvi-2] and corr[kvi-1]. An even step only copies
    corr[kvi-1] to the stash slot after `corr` (the softmax that follows
    overwrites `corr`); the odd step after it folds both tiles in one pass:
    O_acc = ((O_acc + PV[kvi-3]) * corr[kvi-2] + PV[kvi-2]) * corr[kvi-1].
    Each update reads and writes the fp32 O_acc once per two tiles. A tile
    still pending after the last step is folded by `_finalize_hvx`.

    HVX-only, callers guard with `if is_hvx and kvi > 1:` (kvi=0 has no
    P_prev.V_prev; kvi=1 has no corr to fold since the deferred rescale
    pattern starts folding corr[kvi-1] against PV[kvi-2]). Body is
    unconditional; the caller-side kvi check gates whether it runs.

    Pipe (one `wait`/`done` pair per step, as for a one-tile update):
    - `pv_done_consumer.wait()` at entry: gate the PV_cr[(kvi-2) %
      PV_STAGES] read behind T4's HMX-PV(kvi-1) write. `done()` at tail.
    - An even step releases PV[kvi-2]'s slot before reading it at step
      kvi+1. The slot is next written by HMX-PV(kvi+2), which waits on
      `sp_done` for P(kvi+2) from every softmax thread, and each thread
      publishes that only after this function returns at step kvi+1.
    """
    comptime D = head_dim
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    comptime num_hvx_threads = FA_NUM_SFM_HVX
    comptime PV_SLOT_BYTES: Int = BM * D * DT_BYTES
    # The width=64 crouton-pair accesses below declare HVX alignment. The
    # bases are `HMX_ALIGNMENT` allocations; what is not free is the PV ring
    # slot stride, so require it to keep the base's alignment. An unaligned
    # HVX `vmem` does not fault, it silently writes the wrong lanes.
    comptime assert (
        PV_SLOT_BYTES % HVX_VECTOR_SIZE == 0
    ), "PV ring slot stride must be a whole number of HVX vectors"
    comptime ACC = FA_O_ACC_DTYPE

    _ = pv_done_consumer.wait()
    var stash_only = kvi % 2 == 0
    comptime for q in range(N_Q):
        var O_acc_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].O_acc_cr
        )
        var PV_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].PV_cr
        )
        var corr_q = q_ctx[q].corr
        var corr_stash_q = corr_q.unsafe_offset(BM)
        var corr_bits = corr_q.unsafe_bitcast[UInt16]()
        var corr_stash_bits = corr_stash_q.unsafe_bitcast[UInt16]()
        var qr = q_rows_arr[q]
        var o_acc_p = O_acc_cr_q.unsafe_bitcast[Scalar[ACC]]()
        var pv_first_p = (
            PV_cr_q.unsafe_offset(((kvi - 3) % PV_STAGES) * PV_SLOT_BYTES)
        ).unsafe_bitcast[Scalar[dtype]]()
        var pv_second_p = (
            PV_cr_q.unsafe_offset(((kvi - 2) % PV_STAGES) * PV_SLOT_BYTES)
        ).unsafe_bitcast[Scalar[dtype]]()
        # Head+pair partition (matches _prologue_hvx / _softmax / _finalize_hvx)
        # this thread owns spatial-pairs sp = sp0, sp0+nhvx, ... of head q. The
        # SAME thread wrote corr[2*sp] in the previous tile's softmax, wrote
        # the stash and inited O_acc[2*sp], so no read needs a cross-thread
        # barrier.
        var sp0 = _hp_first_owned_pair(team_tid, q, num_hvx_threads)
        # Padding pairs (2*sp >= q_rows) accumulate only discarded O_acc rows
        # (the epilogue DMAs q_rows rows); both paths skip them.
        if stash_only:
            for sp in range(sp0, BM // 2, num_hvx_threads):
                if 2 * sp >= qr:
                    break
                corr_stash_bits.unsafe_offset(
                    2 * sp
                )[] = corr_bits.unsafe_offset(2 * sp)[]
                corr_stash_bits.unsafe_offset(
                    2 * sp + 1
                )[] = corr_bits.unsafe_offset(2 * sp + 1)[]
        else:
            _fold_two_tiles_head[D](
                o_acc_p, pv_first_p, pv_second_p, corr_q, sp0, qr
            )
    pv_done_consumer.done()


@__llvm_metadata(`llvm.hexagon_hvx`)
def _finalize_hvx[
    dtype: DType,
    //,
    head_dim: Int,
    N_Q: Int,
    # False leaves O_acc as the unnormalized numerator (the key-range-split
    # partial); the 1/l multiply then happens in the cross-core reduce.
    normalize: Bool = True,
    # Adds each context's `sink` logit to its rows' denominators.
    has_sink: Bool = False,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    num_kv_tiles: Int,
    q_rows_arr: Array[Int, N_Q],
    team_tid: UInt32,
    pv_done_consumer: QaicPipelineConsumer[
        PV_STAGES, num_consumers=FA_NUM_SFM_HVX
    ],
):
    """HVX-side epilogue finalize: rescale + final add + in-place normalize.

    HVX-only role -- callers must guard with `if is_hvx:`. Body is
    unconditional per HVX thread; internal `num_kv_tiles` gates handle
    edge cases.

    Fused one-pass compute: each pair-cv reads O_acc ONCE, applies rescale
    (num_kv_tiles >= 2) + final add (num_kv_tiles > 0) + in-place normalize,
    and writes O_acc ONCE (vs 3 read+write pairs for a split-block design).

    Math per pair (two consecutive rows, even/odd; `o_even` and `o_odd` are
    the two halves of the fp32 pair, see `FA_O_ACC_DTYPE`):
      * pending tile (the last `_deferred_phase_c` step only stashed, i.e.
        num_kv_tiles >= 3 and last_kvi even):
            o = (o + PV[last_kvi - 2]) * corr_stash[row]
      * rescale (num_kv_tiles >= 2):
            o = o + PV[num_kv_tiles - 2]  (one MAC per crouton pair)
            o_even = o_even * corr[last-1][row_even]
            o_odd  = o_odd  * corr[last-1][row_odd]
      * final add (num_kv_tiles > 0):
            o_even = o_even + PV[last_kvi][row_even]
            o_odd  = o_odd  + PV[last_kvi][row_odd]
      * normalize:
            o_even = o_even * (1 / rs[row_even].sum[0])
            o_odd  = o_odd  * (1 / rs[row_odd].sum[0])

    Pipe wiring: the `pv_done_consumer.wait/done` pair (twice for
    num_kv_tiles >= 2, once for == 1) only DRAINS the last PV ring slots to
    keep the pv_done counter balanced with T4's per-work-item produces -- it
    does NOT order the last-PV read. A 4-consumer `pv_done` cannot gate T4's
    post-loop `_mma_pv(last_kvi)` produce: the first `done` bumps the shared
    consumed counter by 1 (this thread), not 4, so a fast thread's wait still
    snapshots the pre-drain count. That ordering + the HMX->HVX visibility of
    PV_cr[last_kvi] is the caller's `pv_last` handshake
    (`pv_last_consumer.wait()` before this call). (num_kv_tiles == 1 is the
    exception: the single wait DOES gate the sole produce, consumed//4 == 0
    == num_kv_tiles - 1, so single-tile shapes were deterministic before
    `pv_last` existed.) Both `done`s fire AFTER the compute so the slots stay
    reserved for the whole read.
    """
    comptime D = head_dim
    comptime hvx_w: Int = 32
    comptime num_hvx_threads = FA_NUM_SFM_HVX
    comptime d_col_vecs = D // hvx_w
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    comptime PV_SLOT_BYTES: Int = BM * D * DT_BYTES
    # The width=64 crouton-pair accesses below declare HVX alignment. The
    # bases are `HMX_ALIGNMENT` allocations; what is not free is the PV ring
    # slot stride, so require it to keep the base's alignment. An unaligned
    # HVX `vmem` does not fault, it silently writes the wrong lanes.
    comptime assert (
        PV_SLOT_BYTES % HVX_VECTOR_SIZE == 0
    ), "PV ring slot stride must be a whole number of HVX vectors"
    comptime ACC = FA_O_ACC_DTYPE

    if num_kv_tiles > 0:
        var last_kvi = num_kv_tiles - 1
        var one = _o_acc_one[dtype]()
        # A tile left pending by the last `_deferred_phase_c` step (an even
        # step only stashes) is folded together with PV[last-1] by the
        # two-tile update, before the final pass.
        var pending = num_kv_tiles >= 3 and last_kvi % 2 == 0
        var fold_prev = num_kv_tiles >= 2 and not pending

        if num_kv_tiles >= 2:
            _ = pv_done_consumer.wait()
        _ = pv_done_consumer.wait()

        comptime for q in range(N_Q):
            var O_acc_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=q_ctx[q].O_acc_cr
            )
            var PV_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=q_ctx[q].PV_cr
            )
            var corr_q = q_ctx[q].corr
            var rs_q = q_ctx[q].rs
            var qr = q_rows_arr[q]
            var o_acc_p = O_acc_cr_q.unsafe_bitcast[Scalar[ACC]]()
            var pv_p_pending = (
                PV_cr_q.unsafe_offset(
                    ((num_kv_tiles - 3) % PV_STAGES) * PV_SLOT_BYTES
                )
            ).unsafe_bitcast[Scalar[dtype]]()
            var ep_pv_slot_prev = (num_kv_tiles - 2) % PV_STAGES
            var pv_p_prev = (
                PV_cr_q.unsafe_offset(ep_pv_slot_prev * PV_SLOT_BYTES)
            ).unsafe_bitcast[Scalar[dtype]]()
            var ep_pv_slot_last = last_kvi % PV_STAGES
            var pv_p_last = (
                PV_cr_q.unsafe_offset(ep_pv_slot_last * PV_SLOT_BYTES)
            ).unsafe_bitcast[Scalar[dtype]]()

            # Head+pair partition (matches _prologue_hvx / _softmax /
            # _deferred_phase_c): this thread owns spatial-pairs sp = sp0,
            # sp0+nhvx, ... of head q. The SAME thread wrote corr / rs / O_acc
            # for these rows, so all three reads need no cross-thread barrier.
            var sp0 = _hp_first_owned_pair(team_tid, q, num_hvx_threads)
            if pending:
                _fold_two_tiles_head[D](
                    o_acc_p, pv_p_pending, pv_p_prev, corr_q, sp0, qr
                )
            for sp in range(sp0, BM // 2, num_hvx_threads):
                # Skip fully-padded pairs: rows 2*sp, 2*sp+1 >= q_rows are
                # padding, and their finalized O_acc is never read (the
                # bounded `_convert_to_rm` + `_store` touch only q_rows rows).
                if 2 * sp >= qr:
                    break
                # Per-pair scalars: corr and 1/rs.sum, one broadcast per
                # row (even/odd), computed once outside the cv loop.
                var c_ev = SIMD[ACC, hvx_w](
                    corr_q.unsafe_offset(2 * sp)[].cast[ACC]()
                )
                var c_od = SIMD[ACC, hvx_w](
                    corr_q.unsafe_offset(2 * sp + 1)[].cast[ACC]()
                )
                var inv_ev = SIMD[ACC, hvx_w](1)
                var inv_od = SIMD[ACC, hvx_w](1)
                comptime if normalize:
                    var l_ev = rs_q.unsafe_offset(2 * sp)[].sum[0]
                    var l_od = rs_q.unsafe_offset(2 * sp + 1)[].sum[0]
                    comptime if has_sink:
                        var sink = q_ctx[q].sink
                        l_ev += sink_denominator_term(
                            sink, rs_q.unsafe_offset(2 * sp)[].max[0]
                        )
                        l_od += sink_denominator_term(
                            sink, rs_q.unsafe_offset(2 * sp + 1)[].max[0]
                        )
                    inv_ev = SIMD[ACC, hvx_w](
                        (Scalar[FA_STATE_DTYPE](1) / l_ev).cast[ACC]()
                    )
                    inv_od = SIMD[ACC, hvx_w](
                        (Scalar[FA_STATE_DTYPE](1) / l_od).cast[ACC]()
                    )

                comptime for cv in range(d_col_vecs):
                    var pair_off = _crouton_pair_offset[D](2 * sp, cv)

                    # ---- Single O_acc load ----
                    var o = o_acc_p.unsafe_load[
                        width=64, alignment=HVX_VECTOR_SIZE
                    ](pair_off)

                    # Rescale: fold PV[last-1] in, then the per-row corr.
                    if fold_prev:
                        o = _o_acc_scale_rows(
                            _o_acc_add_pv(
                                o,
                                pv_p_prev.unsafe_load[
                                    width=64, alignment=HVX_VECTOR_SIZE
                                ](pair_off),
                                one,
                            ),
                            c_ev,
                            c_od,
                        )

                    # Final add: fold PV[last_kvi] in (no corr).
                    o = _o_acc_add_pv(
                        o,
                        pv_p_last.unsafe_load[
                            width=64, alignment=HVX_VECTOR_SIZE
                        ](pair_off),
                        one,
                    )

                    # Normalize: per-row multiply by 1/rs.sum.
                    comptime if normalize:
                        o = _o_acc_scale_rows(o, inv_ev, inv_od)
                    o_acc_p.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                        pair_off, o
                    )

        # Release both PV ring slots (dones after all reads complete).
        pv_done_consumer.done()
        if num_kv_tiles >= 2:
            pv_done_consumer.done()


@__llvm_metadata(`llvm.hexagon_hvx`)
def _convert_to_rm[
    dtype: DType,
    //,
    head_dim: Int,
    N_Q: Int,
    # Export each real row's unnormalized `(O fp32, m, l)` to the exchange
    # slot block instead of writing row-major fp16 O_rm. Same pipe protocol.
    partial_export: Bool = False,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    q_rows_arr: Array[Int, N_Q],
    team_tid: UInt32,
    o_rm_ready_producer: QaicPipelineProducer[1, num_producers=FA_NUM_HVX],
    work_item_done_consumer: QaicPipelineConsumer[1, num_consumers=FA_NUM_HVX],
    o_acc_ready_consumer: QaicPipelineConsumer[
        1, num_producers=FA_NUM_SFM_HVX, num_consumers=FA_NUM_HVX
    ],
    xch_out: Pointer[Float32, MutUnsafeAnyOrigin] = Pointer[
        Float32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    xch_slot_f32: Int = 0,
):
    """Team-A layout convert: crouton O_acc_cr -> row-major O_rm.

    Convert-team role -- callers must guard with `if is_cvt:`. `O_acc_cr` is
    written by Team B's `_finalize_hvx`, so the read is ordered by the
    `o_acc_ready` handoff, not by program order: `o_acc_ready_consumer.wait()`
    blocks until all four Team-B `done()`s land (each release-fenced), and the
    paired `done()` after the last read frees the buffer for Team B's next
    work-item init.

    Layout conversion only (no compute). Fires `o_rm_ready_producer.done`
    so T4's `_store` can start the DMA-out, then closes the work-item
    with a `work_item_done` rendezvous.

    Pipes:
    - `o_rm_ready_producer.wait()` at entry: per-work-item back-pressure
      on the single O_rm buffer. `.done()` after write releases T4.
    - `o_acc_ready_consumer.wait()` at entry / `done()` after the last
      O_acc_cr read: the cross-team O_acc handoff described above.
    - `work_item_done_consumer.wait/done` at tail: gates this HVX thread
      from starting the next work-item's prologue until T4 finishes
      DMA-out.
    """
    comptime D = head_dim
    comptime hvx_w: Int = 32
    comptime num_hvx_threads = FA_NUM_HVX
    comptime rows_per_hvx = BM // num_hvx_threads
    comptime d_col_vecs = D // hvx_w
    comptime ACC = FA_O_ACC_DTYPE

    _ = o_rm_ready_producer.wait()
    comptime if FA_HVX_TEAMS_DISJOINT:
        _ = o_acc_ready_consumer.wait()
    comptime for q in range(N_Q):
        var O_acc_cr_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].O_acc_cr
        )
        var O_rm_q = Pointer[UInt8, MutUnsafeAnyOrigin](
            unsafe_from_address=q_ctx[q].O_rm
        )
        var qr = q_rows_arr[q]
        var o_acc_p = O_acc_cr_q.unsafe_bitcast[Scalar[ACC]]()
        var o_rm_p = O_rm_q.unsafe_bitcast[Scalar[dtype]]()
        # Head+pair partition MUST match the normalize loop in
        # `_finalize_hvx` (and _prologue_sfm/_softmax/_deferred_phase_c). It
        # is indexed by the TEAM-local id, so Team-A thread k reads exactly
        # the rows Team-B thread k finalized -- a block partition here reads
        # rows nobody normalized into this slot -> lost/zeroed rows (rows
        # outside thread-0's block came out 0 or 2^-18-scaled).
        var sp0_o = _hp_first_owned_pair(team_tid, q, num_hvx_threads)
        for sp in range(sp0_o, BM // 2, num_hvx_threads):
            comptime for parity in range(2):
                var r = 2 * sp + parity
                if r >= qr:
                    continue
                comptime if partial_export:
                    # Slot `r` = `[O: D fp32][m][l]`. A row that saw no key
                    # (an empty slice) carries `l == 0`; pin its `m` to the
                    # decode reduce's empty-partial sentinel so its weight
                    # underflows to exactly 0 against any real sibling.
                    var slot = xch_out.unsafe_offset(
                        (q * BM + r) * xch_slot_f32
                    )
                    var rs_r = q_ctx[q].rs.unsafe_offset(r)[]
                    var l_r = rs_r.sum[0].cast[DType.float32]()
                    var m_r = rs_r.max[0].cast[DType.float32]()
                    if l_r <= Float32(0):
                        m_r = Float32(-1.0e30)
                    slot.unsafe_offset(D)[] = m_r
                    slot.unsafe_offset(D + 1)[] = l_r
                    comptime for cv in range(d_col_vecs):
                        var vv = o_acc_p.unsafe_load[
                            width=hvx_w, alignment=HVX_VECTOR_SIZE
                        ](_o_acc_row_offset[D](r, cv))
                        slot.unsafe_store[
                            width=hvx_w, alignment=HVX_VECTOR_SIZE
                        ](cv * hvx_w, vv.cast[DType.float32]())
                else:
                    comptime for cv in range(d_col_vecs):
                        var vv = o_acc_p.unsafe_load[
                            width=hvx_w, alignment=HVX_VECTOR_SIZE
                        ](_o_acc_row_offset[D](r, cv))
                        o_rm_p.unsafe_store[width=hvx_w](
                            r * D + cv * hvx_w, vv.cast[dtype]()
                        )
    o_rm_ready_producer.done()

    # Last O_acc_cr read is done: hand the buffer back to Team B.
    comptime if FA_HVX_TEAMS_DISJOINT:
        o_acc_ready_consumer.done()

    # Work-item done rendezvous.
    _ = work_item_done_consumer.wait()
    work_item_done_consumer.done()


@inline(.always)
def _store[
    dtype: DType,
    //,
    head_dim: Int,
    o_row_stride_elems: Int,
    N_Q: Int,
    # Keep the work-item handshakes but issue no output DMA (the key-range
    # split's partial leaves through the exchange slots, not O_rm).
    skip_dma: Bool = False,
](
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    q_tile_start_arr: Array[Int, N_Q],
    q_rows_arr: Array[Int, N_Q],
    thread_id: UInt32,
    o_rm_ready_consumer: QaicPipelineConsumer[1, num_producers=FA_NUM_HVX],
    work_item_done_producer: QaicPipelineProducer[1, num_consumers=FA_NUM_HVX],
):
    """T4-side store: DMA O_rm -> DDR.

    T4-only role -- callers must guard with `if is_hmx:` (equivalent to
    `if is_dma:` on dragonfly where T4 is both the HMX and the DMA thread).

    Pipes:
    - `work_item_done_producer.wait` at entry: per-work-item back-pressure
      -- on later work-items in the same launch, T4 blocks until HVX has
      fired all 4 `work_item_done_consumer.done` acks in `_convert_to_rm`
      for the previous work-item.
    - `o_rm_ready_consumer.wait` at entry: gates DMA-out behind HVX's
      writeback in `_convert_to_rm`.
    - `o_rm_ready_consumer.done` at tail: HVX can overwrite O_rm on the
      next work-item.
    - `work_item_done_producer.done` at tail: signals HVX (inside
      `_convert_to_rm`'s rendezvous) that the work-item is complete.
    """
    comptime D = head_dim
    comptime DT_BYTES = size_of[Scalar[dtype]]()

    _ = work_item_done_producer.wait()
    _ = o_rm_ready_consumer.wait()
    comptime for q in range(N_Q):
        var qs = q_tile_start_arr[q]
        var qr = q_rows_arr[q]
        if qr > 0 and not skip_dma:
            var O_rm_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=q_ctx[q].O_rm
            )
            var ho = DMAOps.submit_2d_unsafe(
                thread_id,
                O_rm_q,
                (
                    q_ctx[q].out_head_ddr.unsafe_offset(qs * o_row_stride_elems)
                ).unsafe_bitcast[UInt8](),
                UInt32(qr),
                UInt32(D * DT_BYTES),
                UInt32(o_row_stride_elems * DT_BYTES),
                UInt32(D * DT_BYTES),
                True,
                0,
            )
            _ = qshim_udma_wait(ho)
    o_rm_ready_consumer.done()
    work_item_done_producer.done()


@inline(.never)
def _fa_per_tile_body[
    dtype: DType,
    //,
    head_dim: Int,
    q_row_stride_elems: Int,
    kv_row_stride_elems: Int,
    o_row_stride_elems: Int,
    # Comptime KV-chunk capacity (tiles per CR ring slot). num_chunks =
    # ceildiv(num_kv_tiles, chunk_cap_tiles): 1 when the whole KV fits one
    # slot (= the bulk regime), >1 for chunked streaming.
    chunk_cap_tiles: Int,
    # Comptime CR ring depth (double-buffer minimum = 2). Generalizes the
    # hardcoded 2-slot K_cr/V_cr chunk ring so the caller can deepen the
    # convert<->compute overlap. Must be a power of 2 (QaicPipelineSync depth).
    chunk_count: Int = 2,
    local_window: Int = 0,
    causal: Bool = True,
    paged: Bool = False,
    instrumented: Bool = False,
    lazy_rescale_threshold: Float32 = 0.0,
    N_Q: Int = 1,
    _BN: Int = BN,
    # int8-KV: DMA int8 K/V (1 byte/elem) and widen to fp16 (dequant folded)
    # before the crouton convert. False keeps the fp16 path byte-identical.
    kv_is_int8: Bool = False,
    # MXINT8 (per-`mx_block` int8): 0 = per-tensor `int8_dequant`; > 0 DMAs a
    # per-(token, head, D/mx_block) absmax scale tile per KV tile and widens
    # with it (`_load` scale ring + `_convert` per-block widen). Requires
    # kv_is_int8.
    mx_block: Int = 0,
    # PER-HEAD int8 (mx_block == 0 + distinct K/V deqs). Threaded to `_convert`.
    kv_is_perhead_int8: Bool = False,
    # PER-CHANNEL int8 (mx_block == 0 + per-channel deq D-vectors). Threaded to
    # `_convert` via `perchan_k`/`perchan_v`.
    kv_is_perchan_int8: Bool = False,
    # TEMPORARY probe: one KV tile, QK writeback, no softmax/PV onward.
    debug_qk_only: Bool = False,
    # Start the tile walk at the first tile the sliding window can reach
    # instead of at tile 0. A comptime no-op at `local_window == 0`. Exposed
    # so an A/B can hold both arms in one binary.
    sliding_window_tile_bound: Bool = True,
    # MXINT8 only: prefetch the per-block scale tiles with the K/V ring instead
    # of submitting and waiting them inline. A comptime no-op at
    # `mx_block == 0`. Exposed so an A/B can hold both arms in one binary.
    kv_scale_prefetch: Bool = True,
    # Key-range-split partial mode (decode M=8 kernel version). The caller hands
    # this core a contiguous KV tile slice `[kv_tile_lo, kv_tile_lo +
    # kv_tile_n)` and the body stops one step early: the O accumulator is left
    # UNNORMALIZED and, instead of the row-major convert + output DMA, each real
    # row's `(O fp32, m, l)` is exported to the `xch_out` exchange slot for a
    # cross-core reduce; context `q` exports rows `q * BM` on. Requires
    # `local_window == 0`.
    kv_split_partial: Bool = False,
    # K/V ring geometry (see `_load`). Callers that keep the defaults are
    # unchanged; the decode HMX kernel sweeps tile rows (`_BN`) x these.
    kv_ring: Int = KV_RING_STAGES,
    kv_prefetch: Int = KV_PREFETCH_STAGES,
    # See `_load`. The K and V croutons are still built separately
    # (`_cm_f16_to_crouton` / `_rm_f16_to_crouton`) from the one DMA'd tile.
    # On int8 the V data DMA is skipped the same way, so the caller aliases
    # the V int8 ring to K's; the per-block scale tiles are still fetched and
    # waited per side.
    kv_shared: Bool = False,
    # int8 A/B knobs, see `_convert`. Defaults = shipped.
    int8_sc_hoist: Bool = True,
    int8_aligned_loads: Bool = True,
    int8_fused: Bool = True,
    int8_own_pack: Bool = False,
    int8_shared_builder: Bool = True,
    # Q rows sharing one query position (see `update_and_write_p`); the
    # caller then passes `current_t` as position x `rows_per_pos` + first row.
    rows_per_pos: Int = 1,
    # V tile width and source row stride (see `_load`); the PV product,
    # O accumulator and store are `v_dim` wide.
    v_dim: Int = head_dim,
    v_row_stride_elems: Int = kv_row_stride_elems,
    # K rope columns and source row stride (see `_load`).
    k_rope_dim: Int = 0,
    rope_row_stride_elems: Int = 0,
    # Top-k sparse key walk (see `_load`). Key slots, not cache positions:
    # `kv_len` counts the compacted `paged_meta.sparse_rows`.
    sparse_kv: Bool = False,
    # Rows per page of the paged KV cache; the sparse walk needs it comptime.
    kv_page_size: Int = 0,
    # Adds each context's `sink` logit to its softmax denominator (see
    # `_finalize_hvx`).
    has_sink: Bool = False,
    # Entries per row list when the walk covers a request's union of selected
    # blocks (see `_kv_tile_start`); 0 = dense.
    selected_block_count: Int = 0,
    # The sparse walk's rows are physical cache rows (see `_load`).
    sparse_physical: Bool = False,
    # Physical rows may name a second cache (see `_load`).
    sparse_two_bases: Bool = False,
    # `sparse_kv` with the request's latent rows in VTCM (`kv_resident`): the
    # convert threads copy a tile's listed rows from there when
    # `kv_resident_on`, and the load thread issues no K descriptor for it.
    sparse_resident: Bool = False,
    # Deferred-KV mode: `paged_meta`'s map supplies each block's mapped VA
    # (see `_kv_dma_src`). Pointer mode (`MapT` = `NoPageMap`) compiles none
    # of the deferred path.
    MapT: PageMap = NoPageMap,
](
    # Per-Q state bundled into FAPerQContext slots. N_Q=1 is the single-Q
    # path; N_Q>1 wraps the per-Q operations in `comptime for q in
    # range(N_Q)`.
    q_ctx: Array[FAPerQContext[dtype], N_Q],
    k_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    v_head_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_len: Int,
    kv_len: Int,
    current_t: Int,
    K_rm_addr: Array[Int, kv_ring],
    V_rm_addr: Array[Int, kv_ring],
    # Chunk-resident crouton buffers (CR ring, depth `chunk_count`). Slot
    # c % chunk_count holds chunk c's `chunk_cap_tiles` croutons, packed at
    # `(kvi-cs)*{K,V}_CR_TILE_BYTES`. Depth 2 (default) is the double-buffer
    # convert<->compute overlap.
    K_cr_chunk_addr: Array[Int, chunk_count],
    V_cr_chunk_addr: Array[Int, chunk_count],
    q_flat: QAicHMXDims,
    qk_dims: HMXMatmulDims,
    pv_dims: HMXMatmulDims,
    thread_id: UInt32,
    is_hmx: Bool,
    is_dma: Bool,
    is_hvx: Bool,
    # HVX team roles (see FA_NUM_HVX_TEAMS). `is_cvt` == Team A (convert),
    # `is_sfm` == Team B (softmax + correction); disjoint, and their union is
    # `is_hvx` widened to FA_NUM_HVX_TOTAL threads. `team_tid` is the
    # team-LOCAL id in [0, FA_NUM_HVX) that every row/pair partition indexes
    # by -- `thread_id` stays the raw launched id for DMA + instrumentation.
    # aic100 defaults reproduce the pre-team single-team behavior.
    is_cvt: Bool,
    is_sfm: Bool,
    team_tid: UInt32,
    scale: Scalar[dtype],
    paged_meta: PagedTileMeta[MapT] = PagedTileMeta[MapT](),
    K_cr_bulk_addr: Int = 0,
    V_cr_bulk_addr: Int = 0,
    tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin] = Pointer[
        UInt64, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # int8-KV rings + per-tensor dequant (read only when `kv_is_int8`). The
    # int8 K/V DMAs (prologue prefetch + hoisted `_load`) fill these 1-byte/elem
    # rings; `_convert` widens them into the fp16 K_rm/V_rm rings.
    int8_dequant: Float32 = 1.0,
    # PER-HEAD int8: the V deq (K uses `int8_dequant`). Ignored unless perhead.
    int8_deq_v: Float32 = 1.0,
    # PER-CHANNEL int8: this kv-head's FROZEN per-channel deq D-vectors (fp16,
    # `head_dim` each), resident in VTCM. Threaded to `_convert`; dangling
    # unless
    # `kv_is_perchan_int8`.
    perchan_k: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    perchan_v: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    K_rm_i8_addr: Array[Int, kv_ring] = Array[Int, kv_ring](fill=Int(0)),
    V_rm_i8_addr: Array[Int, kv_ring] = Array[Int, kv_ring](fill=Int(0)),
    # MXINT8 per-block scale ring (fp16 tile per KV ring slot) + paged scale
    # bases/strides. Read only when `mx_block > 0`: `_load` DMAs each tile's
    # scales into slot [stage], `_convert` widens int8 with them. Parallels the
    # int8 KV ring (same `stage` index / pipe gate).
    Ksc_addr: Array[Int, kv_ring] = Array[Int, kv_ring](fill=Int(0)),
    Vsc_addr: Array[Int, kv_ring] = Array[Int, kv_ring](fill=Int(0)),
    kv_scale_k_base: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    kv_scale_v_base: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    scale_paged_meta: PagedTileMeta = PagedTileMeta(),
    # `kv_split_partial` operands: this core's KV tile slice and the fp32
    # exchange slot block (`xch_slot_f32` fp32 per row, `[O: D][m][l]`).
    kv_tile_lo: Int = 0,
    kv_tile_n: Int = 0,
    xch_out: Pointer[Float32, MutUnsafeAnyOrigin] = Pointer[
        Float32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    xch_slot_f32: Int = 0,
    # Split-barrier pipe plumbing. Defaults are dangling sentinels; real
    # callers always wire concrete pipes.
    # 1-producer / 4-consumer pipe: T4 (HMX/DMA) is the producer,
    # T0-T3 (HVX threads) are the 4 consumers. Each HVX thread calls
    # both `wait()` and `done()` independently -- the pipe accumulates 4
    # `consumed` acks per producer `done()` and only releases the ring
    # slot back to the producer once all 4 acks land. No external barrier
    # required; the pipe is self-contained for cross-thread sync.
    kv_rm_producer: QaicPipelineProducer[
        kv_prefetch, num_consumers=FA_NUM_HVX
    ] = QaicPipelineProducer[kv_prefetch, num_consumers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    kv_rm_consumer: QaicPipelineConsumer[
        kv_prefetch, num_consumers=FA_NUM_HVX
    ] = QaicPipelineConsumer[kv_prefetch, num_consumers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    # Per-TEAM 4-thread named barriers, one per HVX team. `cvt_syncpoint`
    # coordinates Team A among itself at the pre-convert rendezvous (the
    # crouton convert op requires all 4 of its threads to arrive at its
    # entry); `sfm_syncpoint` coordinates Team B at the per-tile compute
    # lockstep and the epilogue O_acc fence. Both count to FA_NUM_HVX (4),
    # never to FA_NUM_HVX_TOTAL -- the two teams must never share a
    # syncpoint, which is the whole reason the roles are split. The HMX/DMA
    # role participates in neither. Separate primitive from the T8<->HVX
    # pipes -- named barriers for intra-team sync, pipes for cross-role sync.
    cvt_syncpoint: Pointer[Int32, MutUnsafeUntrackedOrigin] = Pointer[
        Int32, MutUnsafeUntrackedOrigin
    ].unsafe_dangling(),
    sfm_syncpoint: Pointer[Int32, MutUnsafeUntrackedOrigin] = Pointer[
        Int32, MutUnsafeUntrackedOrigin
    ].unsafe_dangling(),
    # Per-CHUNK croutonise -> HMX-QK handoff on the CR ring (depth
    # `chunk_count`, default 2 = double-buffer). 4-producer (HVX threads) /
    # 1-consumer (T4). Each HVX thread calls `chunk_ready_producer.wait()`
    # once before a chunk's first croutonise (reserving the CR slot; the
    # depth-`chunk_count` back-pressure is the CR WAR gate against the
    # chunk-`chunk_count`-back last read) and `chunk_ready_producer.done()`
    # once after its last (so 4 acks == one chunk reserved). T4 calls
    # `chunk_ready_consumer.done()` after that chunk's last MMA-PV read frees
    # the slot. Convert->QK ordering is the SEPARATE `convert_ready` pipe below;
    # this pipe's WAR release is deferred one chunk and must NOT gate the QK.
    chunk_ready_producer: QaicPipelineProducer[
        chunk_count, num_producers=FA_NUM_HVX
    ] = QaicPipelineProducer[chunk_count, num_producers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    chunk_ready_consumer: QaicPipelineConsumer[
        chunk_count, num_producers=FA_NUM_HVX
    ] = QaicPipelineConsumer[chunk_count, num_producers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    # Per-TILE croutonise -> HMX-QK ordering handoff. 4-producer (HVX threads)
    # / 1-consumer (T4). Each HVX thread calls `convert_ready_producer.done()`
    # once after a tile's croutonise (4 acks == tile kvi's crouton published);
    # T4 calls `convert_ready_consumer.wait()` then `done()` before that tile's
    # QK, so the QK reads the CR slot only after that tile's OWN convert wrote
    # it. Distinct from the `chunk_ready` WAR gate above whose deferred release
    # would gate early (reading a stale CR slot). The producer needs no
    # slot-reservation
    # `wait()` -- back-pressure is already the `chunk_ready` WAR gate; this pipe
    # carries no ring data, only the produced/consumed ordering counters.
    convert_ready_producer: QaicPipelineProducer[
        chunk_count, num_producers=FA_NUM_HVX
    ] = QaicPipelineProducer[chunk_count, num_producers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    convert_ready_consumer: QaicPipelineConsumer[
        chunk_count, num_producers=FA_NUM_HVX
    ] = QaicPipelineConsumer[chunk_count, num_producers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    # HMX-QK -> HVX-softmax signal pipe on the S ring. 1-producer (T4) /
    # 4-consumer (HVX threads), depth SP_STAGES. T4 calls
    # `qk_done_producer.done()` after the HMX-QK dispatch; each HVX thread
    # calls `qk_done_consumer.wait()` then `done()` before softmax, so
    # softmax(K) reads S_addr[K % SP_STAGES] only after HMX-QK(K) wrote it.
    qk_done_producer: QaicPipelineProducer[
        SP_STAGES, num_consumers=FA_NUM_SFM_HVX
    ] = QaicPipelineProducer[SP_STAGES, num_consumers=FA_NUM_SFM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    qk_done_consumer: QaicPipelineConsumer[
        SP_STAGES, num_consumers=FA_NUM_SFM_HVX
    ] = QaicPipelineConsumer[SP_STAGES, num_consumers=FA_NUM_SFM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    # HVX-softmax -> HMX-PV signal pipe on the P ring. 4-producer (HVX
    # threads) / 1-consumer (T4), depth SP_STAGES. Each HVX thread calls
    # `sp_done_producer.done()` after softmax(K) writes P_addr[K % SP_STAGES];
    # T4 calls `sp_done_consumer.wait()` then `done()` before HMX-PV(K) reads
    # that slot in the next iteration.
    sp_done_producer: QaicPipelineProducer[
        SP_STAGES, num_producers=FA_NUM_SFM_HVX
    ] = QaicPipelineProducer[SP_STAGES, num_producers=FA_NUM_SFM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    sp_done_consumer: QaicPipelineConsumer[
        SP_STAGES, num_producers=FA_NUM_SFM_HVX
    ] = QaicPipelineConsumer[SP_STAGES, num_producers=FA_NUM_SFM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    # HMX-PV -> HVX deferred-Phase-C signal pipe on the PV_cr ring.
    # 1-producer (T4) / 4-consumer (HVX threads), depth PV_STAGES. T4 calls
    # `pv_done_producer.done()` after each HMX-PV write of PV_cr[K % PV_STAGES]
    # (main loop and epilogue); each HVX thread calls `pv_done_consumer.wait()`
    # then `done()` before reading a PV_cr slot in deferred Phase-C / the
    # epilogue rescale + final-add.
    pv_done_producer: QaicPipelineProducer[
        PV_STAGES, num_consumers=FA_NUM_SFM_HVX
    ] = QaicPipelineProducer[PV_STAGES, num_consumers=FA_NUM_SFM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    pv_done_consumer: QaicPipelineConsumer[
        PV_STAGES, num_consumers=FA_NUM_SFM_HVX
    ] = QaicPipelineConsumer[PV_STAGES, num_consumers=FA_NUM_SFM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    # Epilogue last-PV ordering pipe (replaces the former epilogue team
    # barrier). 1-producer (T4) / 4-consumer (HVX), depth 1. T4 calls
    # `pv_last_producer.done()` after the post-loop HMX-PV(last_kvi) write;
    # each HVX thread calls `pv_last_consumer.wait()` before `_finalize_hvx`
    # reads PV_cr[last_kvi] and `.done()` after. This supplies the ordering
    # `_finalize_hvx`'s own `pv_done` waits cannot (they only gate produced
    # >= num_kv_tiles - 1). Carries no ring data -- the PV_cr WAR is already
    # protected by `pv_done` + `o_rm_ready` back-pressure -- so the producer
    # needs no slot-reservation `wait()`; `done()` (release) + the consumer's
    # `wait()` (acquire) form the handshake.
    pv_last_producer: QaicPipelineProducer[
        1, num_consumers=FA_NUM_SFM_HVX
    ] = QaicPipelineProducer[1, num_consumers=FA_NUM_SFM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    pv_last_consumer: QaicPipelineConsumer[
        1, num_consumers=FA_NUM_SFM_HVX
    ] = QaicPipelineConsumer[1, num_consumers=FA_NUM_SFM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    # Q DMA -> HVX convert handoff. 1-producer (T4) / 4-consumer (HVX),
    # depth 1. T4 calls `q_dma_done_producer.wait()` before its Q DMA submit
    # (per-work-item back-pressure so the single Q_rm buffer isn't overwritten
    # while HVX is still reading it) and `.done()` after `qshim_udma_wait`.
    # Each HVX thread calls `q_dma_done_consumer.wait()` before the crouton
    # convert reads Q_rm and `.done()` after finishing its share.
    q_dma_done_producer: QaicPipelineProducer[
        1, num_consumers=FA_NUM_HVX
    ] = QaicPipelineProducer[1, num_consumers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    q_dma_done_consumer: QaicPipelineConsumer[
        1, num_consumers=FA_NUM_HVX
    ] = QaicPipelineConsumer[1, num_consumers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    # Q crouton convert -> HMX-QK handoff. 4-producer (HVX) / 1-consumer
    # (T4), depth 1. Each HVX thread calls `q_cr_ready_producer.wait()`
    # before its share of the crouton convert (per-work-item back-pressure
    # on the single Q_cr buffer: HVX blocks on the next work-item until T4
    # has fired `.done()` for the previous) and `.done()` after finishing
    # its share of the Q_cr write. T4 calls `q_cr_ready_consumer.wait()`
    # once before the main kvi loop's first HMX-QK reads Q_cr and `.done()`
    # once after the main loop (Q_cr is not touched by the epilogue).
    q_cr_ready_producer: QaicPipelineProducer[
        1, num_producers=FA_NUM_HVX
    ] = QaicPipelineProducer[1, num_producers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    q_cr_ready_consumer: QaicPipelineConsumer[
        1, num_producers=FA_NUM_HVX
    ] = QaicPipelineConsumer[1, num_producers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    # HVX normalize -> T4 DMA-out handoff. 4-producer (HVX) / 1-consumer
    # (T4), depth 1. Each HVX thread calls `o_rm_ready_producer.wait()`
    # before its share of the normalize write to O_rm (per-work-item back-
    # pressure on the single O_rm buffer: HVX blocks on the next work-item
    # until T4 has fired consumer.done() for the previous). `.done()`
    # fires after each HVX thread finishes its share. T4 calls
    # `o_rm_ready_consumer.wait()` before the DMA-out submit and
    # `.done()` after `qshim_udma_wait` (DMA hardware finished reading
    # O_rm).
    o_rm_ready_producer: QaicPipelineProducer[
        1, num_producers=FA_NUM_HVX
    ] = QaicPipelineProducer[1, num_producers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    o_rm_ready_consumer: QaicPipelineConsumer[
        1, num_producers=FA_NUM_HVX
    ] = QaicPipelineConsumer[1, num_producers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    # T4 DMA-out done -> Team-A next-work-item gate. 1-producer (T4) /
    # FA_NUM_HVX-consumer (Team A), depth 1. This remains the original
    # per-team endpoint: Team A cannot reuse Q/O scratch until T4 finishes the
    # output DMA. Team B is independently back-pressured by the depth-1
    # `o_acc_ready` WAR handoff and must not join this pipe.
    #
    # T4 calls `work_item_done_producer.wait()` before its DMA-out submit
    # (blocking on the next work-item until all FA_NUM_HVX acks for the
    # previous landed); `.done()` fires after `qshim_udma_wait`. Each HVX
    # Team-A thread waits then acks at the end of `_convert_to_rm`.
    work_item_done_producer: QaicPipelineProducer[
        1, num_consumers=FA_NUM_HVX
    ] = QaicPipelineProducer[1, num_consumers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    work_item_done_consumer: QaicPipelineConsumer[
        1, num_consumers=FA_NUM_HVX
    ] = QaicPipelineConsumer[1, num_consumers=FA_NUM_HVX](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    # Team B -> Team A O_acc handoff, depth 1. 4-producer (Team B) /
    # 4-consumer (Team A). `O_acc_cr` is the only buffer the two teams share
    # (Team B finalizes it, Team A converts it to row-major), and they hold
    # DISJOINT syncpoints by construction, so the fence has to be a pipe:
    # Team B `done()`s after `_finalize_hvx` (4 acks == O_acc published),
    # Team A `wait()`s before `_convert_to_rm` and `done()`s after its last
    # read, which is also the WAR gate for Team B's next-work-item zero-fill
    # in `_prologue_sfm`. On aic100 (FA_NUM_HVX_TEAMS == 1) both endpoints are
    # the same four threads and the pair degenerates to the program-order
    # dependency the pre-team code relied on.
    o_acc_ready_producer: QaicPipelineProducer[
        1, num_producers=FA_NUM_SFM_HVX, num_consumers=FA_NUM_HVX
    ] = QaicPipelineProducer[
        1, num_producers=FA_NUM_SFM_HVX, num_consumers=FA_NUM_HVX
    ](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    o_acc_ready_consumer: QaicPipelineConsumer[
        1, num_producers=FA_NUM_SFM_HVX, num_consumers=FA_NUM_HVX
    ] = QaicPipelineConsumer[
        1, num_producers=FA_NUM_SFM_HVX, num_consumers=FA_NUM_HVX
    ](
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
        Pointer[_QAicCounter, MutUnsafeUntrackedOrigin].unsafe_dangling(),
    ),
    # K rope source (see `k_rope_dim`): base with the column offset folded
    # in, and its paged geometry. Unread at k_rope_dim 0.
    k_rope_ddr: Pointer[Scalar[dtype], MutUnsafeAnyOrigin] = Pointer[
        Scalar[dtype], MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    rope_paged_meta: PagedTileMeta = PagedTileMeta(),
    # int8 only: MXINT8 scales of the rope columns (see `_load`).
    k_rope_sc_ddr: Pointer[Float16, MutUnsafeAnyOrigin] = Pointer[
        Float16, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    rope_sc_paged_meta: PagedTileMeta = PagedTileMeta(),
    # This row's record (see `_sparse_submit_row_lists`); read only when
    # `selected_block_count > 0`.
    sparse: Pointer[UInt32, MutUnsafeAnyOrigin] = Pointer[
        UInt32, MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    # `sparse_resident` only: latent row `r` of the request at `r * head_dim`,
    # and whether it holds every row the list names.
    kv_resident: Pointer[Scalar[dtype], MutUnsafeAnyOrigin] = Pointer[
        Scalar[dtype], MutUnsafeAnyOrigin
    ].unsafe_dangling(),
    kv_resident_on: Bool = False,
) where (chunk_count == 1 or chunk_count.is_power_of_two()) and (
    kv_prefetch == 1 or kv_prefetch.is_power_of_two()
):
    # ==================================================================
    # Per-Q tile geometry + shared num_kv_tiles
    # ==================================================================
    comptime D = head_dim
    comptime DV = v_dim
    comptime DK = D - k_rope_dim
    comptime DT_BYTES = size_of[Scalar[dtype]]()
    # KV cache element size, the unit `_kv_dma_src` needs:
    # one byte on the int8 path, `DT_BYTES` on fp16.
    comptime _KV_ELEM_BYTES = 1 if kv_is_int8 else DT_BYTES
    comptime assert not sparse_kv or (
        paged
        and kv_shared
        and not kv_is_int8
        and k_rope_dim == 0
        and local_window == 0
    ), "sparse_kv gathers one fp16 paged latent row per key slot"
    # On the disjoint-team target the POC uses only T4-T5 for softmax. T6-T7
    # remain in the launch mask but own no role and exit before per-item work.
    if not is_cvt and not is_sfm and not is_hmx:
        return
    # Per-tile crouton byte stride inside a chunk CR slot (matches the bulk
    # helper's `kvi * BN * D * DT_BYTES` packing).
    comptime K_CR_TILE_BYTES = _BN * D * DT_BYTES
    comptime V_CR_TILE_BYTES = _BN * DV * DT_BYTES

    var q_tile_start_arr = Array[Int, N_Q](fill=Int(0))
    var q_rows_arr = Array[Int, N_Q](fill=Int(0))
    var q_global_base_arr = Array[Int, N_Q](fill=Int(0))
    comptime for q in range(N_Q):
        var t_q = q_ctx[q].t
        var qs = t_q * BM
        var qr = BM
        if qs + qr > q_len:
            qr = q_len - qs
        q_tile_start_arr[q] = qs
        q_rows_arr[q] = qr
        q_global_base_arr[q] = current_t + qs
    var n_live_q = ceildiv(q_len, BM) if q_len > 0 else 0

    var num_kv_tiles = 0
    comptime if not causal:
        num_kv_tiles = ceildiv(kv_len, _BN)
    else:
        comptime for q in range(N_Q):
            var max_q_global_in_tile_q = (
                q_global_base_arr[q] + q_rows_arr[q] - 1
            )
            var max_kv_global_q = max_q_global_in_tile_q
            if kv_len - 1 < max_kv_global_q:
                max_kv_global_q = kv_len - 1
            var last_kv_tile_inclusive_q = max_kv_global_q // _BN
            var nkv_q = last_kv_tile_inclusive_q + 1
            if nkv_q > num_kv_tiles:
                num_kv_tiles = nkv_q
    if num_kv_tiles > ceildiv(kv_len, _BN):
        num_kv_tiles = ceildiv(kv_len, _BN)
    comptime if debug_qk_only:
        if num_kv_tiles > 3:
            num_kv_tiles = 3

    # Sliding-window lower bound on the tile walk. The causal path bounds the
    # upper end per query row; the non-causal path walks through `kv_len`.
    # Without this lower bound, every tile from 0 is still fetched and then
    # masked to -inf, so a windowed layer costs what a global one costs.
    #
    # A column is live for SOME row of this work item only at or above
    # `start_min = max(0, min_q(q_global_base) - local_window + 1)`, so tile t
    # is entirely masked iff `(t+1)*_BN <= start_min` and the first live tile is
    # `start_min // _BN`. Unlike decode, a fully masked tile here is already a
    # numerical no-op -- `FAOnlineSoftmax` leaves the running (m, l) untouched,
    # writes P = 0 and sets corr = 1 for an all-masked row -- so the skip is
    # exact rather than annihilated later, and it also drops a latent `0 * inf`
    # on a pathological V.
    #
    # `kvi` below stays the LIVE-tile ordinal (0-based) so every ring, chunk,
    # stage and epilogue index is unchanged; `kv_tile_base` is added back only
    # where a GLOBAL key column is meant.
    var kv_tile_base = 0
    comptime if (
        sliding_window_tile_bound
        and local_window > 0
        and selected_block_count == 0
    ):
        var q_min_global = -1
        comptime for q in range(N_Q):
            if q_rows_arr[q] > 0:
                if q_min_global < 0 or q_global_base_arr[q] < q_min_global:
                    q_min_global = q_global_base_arr[q]
        var win_start = q_min_global - local_window + 1
        if q_min_global >= 0 and win_start > 0:
            kv_tile_base = win_start // _BN
            if kv_tile_base > num_kv_tiles:
                kv_tile_base = num_kv_tiles
        num_kv_tiles -= kv_tile_base
    # Key-range split: the caller's slice replaces the causal walk. The same
    # `kv_tile_base` plumbing the sliding-window bound uses carries the slice
    # start into every DMA source offset and mask column, and `kv_tile_n` may
    # be 0 (a core with no tiles exports an empty partial).
    comptime assert not (has_sink and kv_split_partial), (
        "attention sinks need the normalizing finalize; the key-range-split"
        " partial defers it to a reduce that does not add them"
    )
    comptime if kv_split_partial:
        comptime assert local_window == 0, (
            "kv_split_partial is GLOBAL-only: the heads-as-rows Q tile"
            " shares one key position across rows"
        )
        kv_tile_base = kv_tile_lo
        num_kv_tiles = kv_tile_n
    # Sparse: the walk is a row's list slots; the key-range split's slice is a
    # range of them, already in `kv_tile_n`.
    comptime assert (
        selected_block_count == 0 or kv_split_partial
    ), "sparse attention is wired for the key-range-split decode only"
    comptime assert not (
        selected_block_count > 0 and k_rope_dim > 0
    ), "sparse attention is not wired for the rope-split K tile"

    var sm = FAOnlineSoftmax[
        dtype,
        BM,
        _BN,
        FA_NUM_SFM_HVX,
        local_window,
        lazy_rescale_threshold,
        causal,
    ]()

    var K_handles = Array[UInt32, kv_ring](fill=UInt32(0))
    var V_handles = Array[UInt32, kv_ring](fill=UInt32(0))
    var Kr_handles = Array[UInt32, kv_ring](fill=UInt32(0))
    var Krsc_handles = Array[UInt32, kv_ring](fill=UInt32(0))
    # MXINT8 scale-DMA handles, parallel to the K/V ones. Written and waited
    # only on the `mx_block > 0` path.
    var Ksc_handles = Array[UInt32, kv_ring](fill=UInt32(0))
    var Vsc_handles = Array[UInt32, kv_ring](fill=UInt32(0))

    # ==================================================================
    # PROLOGUE
    # ==================================================================

    # HMX/DMA-thread Q load (T8 on the two-team target): row-major Q from DDR
    # into VTCM Q_rm.
    if is_dma:
        comptime if debug_qk_only:
            _qk_trace[1, msg="[TRACE] T8 REACHED Q DMA BRANCH\n"]()
        _ = q_dma_done_producer.wait()
        comptime for q in range(N_Q):
            var qs = q_tile_start_arr[q]
            var qr = q_rows_arr[q]
            if qr > 0:
                var Q_rm_q = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=q_ctx[q].Q_rm
                )
                var hq = DMAOps.submit_2d_unsafe(
                    thread_id,
                    (
                        q_ctx[q].q_head_ddr.unsafe_offset(
                            qs * q_row_stride_elems
                        )
                    ).unsafe_bitcast[UInt8](),
                    Q_rm_q,
                    UInt32(qr),
                    UInt32(D * DT_BYTES),
                    UInt32(D * DT_BYTES),
                    UInt32(q_row_stride_elems * DT_BYTES),
                    True,
                    0,
                )
                comptime if debug_qk_only and q == 0:
                    _qk_trace[2, msg="[TRACE] T8 Q DMA SUBMIT RETURNED\n"]()
                _ = qshim_udma_wait(hq)
                comptime if debug_qk_only and q == 0:
                    _qk_trace[3, msg="[TRACE] T8 Q DMA WAIT RETURNED\n"]()
        q_dma_done_producer.done()
        comptime if debug_qk_only:
            _qk_trace[4, msg="[TRACE] T8 Q DMA PUBLISHED TO TEAM A\n"]()

    # Team A: Q crouton convert (M-aware for partial tiles).
    @__llvm_metadata(`llvm.hexagon_hvx`)
    def _hvx_prologue_cvt() {
        ref q_ctx,
        ref q_rows_arr,
        var team_tid,
        imm q_flat,
        imm qk_dims,
        imm q_dma_done_consumer,
        imm q_cr_ready_producer,
    }:
        _prologue_cvt[head_dim, N_Q, debug_qk_only=debug_qk_only](
            q_ctx,
            q_rows_arr,
            team_tid,
            q_flat,
            qk_dims.lhs_crouton,
            q_dma_done_consumer,
            q_cr_ready_producer,
        )

    if is_cvt:
        _hvx_prologue_cvt()

    # Team B: rs init. Split off Team A's Q convert so the thread that
    # inits a (head, row) is the one that later softmaxes it.
    @__llvm_metadata(`llvm.hexagon_hvx`)
    def _hvx_prologue_sfm() {ref q_ctx, var team_tid}:
        _prologue_sfm[head_dim, N_Q](q_ctx, team_tid)

    if is_sfm:
        _hvx_prologue_sfm()

    # Single-team arches (aic100): no second team, so `O_acc_cr` has no
    # cross-team reader and needs no `o_acc_ready` acquire -- the same thread
    # fills, accumulates and converts it, and program order is the gate. Keep
    # the fill in the prologue exactly where the pre-team body had it, so this
    # path stays byte-identical. The disjoint-team path instead fills behind the
    # WAR acquire in `_o_acc_init_sfm`, at the first tile's compute step.
    comptime if debug_qk_only and FA_HVX_TEAMS_DISJOINT:
        if is_sfm:
            _ = o_acc_ready_producer.wait()
    comptime if not FA_HVX_TEAMS_DISJOINT or debug_qk_only:
        if is_sfm:
            _o_acc_fill_sfm[v_dim, N_Q](q_ctx, team_tid)

    # T4 initial K/V DMAs (kv_prefetch kick-off DMAs).
    if is_dma:
        var n_prefetch = num_kv_tiles
        if n_prefetch > kv_prefetch:
            n_prefetch = kv_prefetch
        for pi in range(n_prefetch):
            var pi_start = _kv_tile_start[selected_block_count, _BN](
                kv_tile_base + pi, sparse
            )
            var pi_rows = _BN
            if pi_start + pi_rows > kv_len:
                pi_rows = kv_len - pi_start
            if pi_rows <= 0:
                continue
            var k_src = _kv_dma_src_wide[paged, elem_bytes=_KV_ELEM_BYTES](
                k_head_ddr.unsafe_bitcast[UInt8](),
                paged_meta.k_base_off_bytes,
                pi_start,
                kv_row_stride_elems,
                paged_meta,
            )
            var v_src = _kv_dma_src_wide[paged, elem_bytes=_KV_ELEM_BYTES](
                v_head_ddr.unsafe_bitcast[UInt8](),
                paged_meta.v_base_off_bytes,
                pi_start,
                v_row_stride_elems,
                paged_meta,
            )
            comptime if selected_block_count > 0:
                var k_dst_s: Pointer[UInt8, MutUnsafeAnyOrigin]
                var v_dst_s: Pointer[UInt8, MutUnsafeAnyOrigin]
                comptime if kv_is_int8:
                    k_dst_s = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=K_rm_i8_addr[pi]
                    )
                    v_dst_s = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=V_rm_i8_addr[pi]
                    )
                else:
                    k_dst_s = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=K_rm_addr[pi]
                    )
                    v_dst_s = Pointer[UInt8, MutUnsafeAnyOrigin](
                        unsafe_from_address=V_rm_addr[pi]
                    )
                K_handles[pi] = _submit_kv_tile_sparse[
                    DK * _KV_ELEM_BYTES,
                    D * _KV_ELEM_BYTES,
                    kv_row_stride_elems * _KV_ELEM_BYTES,
                    DV * _KV_ELEM_BYTES,
                    DV * _KV_ELEM_BYTES,
                    v_row_stride_elems * _KV_ELEM_BYTES,
                    kv_shared,
                ](
                    thread_id,
                    k_src,
                    k_dst_s,
                    v_src,
                    v_dst_s,
                    pi_rows,
                )
            elif kv_is_int8:
                # int8 kick-off DMA into the int8 ring (1 byte/elem);
                # `k_head_ddr` is the int8-correct byte base. Widened to fp16
                # by `_convert`.
                var k_dst_b = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=K_rm_i8_addr[pi]
                )
                var v_dst_b = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=V_rm_i8_addr[pi]
                )
                K_handles[pi] = DMAOps.submit_2d_unsafe(
                    thread_id,
                    k_src,
                    k_dst_b,
                    UInt32(pi_rows),
                    UInt32(DK * 1),
                    UInt32(D * 1),
                    UInt32(kv_row_stride_elems * 1),
                    True,
                    0,
                )
                comptime if not kv_shared:
                    V_handles[pi] = DMAOps.submit_2d_unsafe(
                        thread_id,
                        v_src,
                        v_dst_b,
                        UInt32(pi_rows),
                        UInt32(DV * 1),
                        UInt32(DV * 1),
                        UInt32(v_row_stride_elems * 1),
                        True,
                        0,
                    )
            else:
                var k_dst_b = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=K_rm_addr[pi]
                )
                var v_dst_b = Pointer[UInt8, MutUnsafeAnyOrigin](
                    unsafe_from_address=V_rm_addr[pi]
                )
                var k_dma = True
                comptime if sparse_resident:
                    k_dma = not kv_resident_on
                if k_dma:
                    K_handles[pi] = _submit_k_tile[
                        sparse_kv,
                        kv_page_size,
                        _BN,
                        D,
                        DK,
                        sparse_physical,
                        sparse_two_bases,
                    ](
                        thread_id,
                        k_head_ddr,
                        k_dst_b,
                        k_src,
                        pi_start,
                        pi_rows,
                        kv_row_stride_elems,
                        paged_meta,
                    )
                comptime if not kv_shared:
                    V_handles[pi] = DMAOps.submit_2d_unsafe(
                        thread_id,
                        v_src,
                        v_dst_b,
                        UInt32(pi_rows),
                        UInt32(DV * DT_BYTES),
                        UInt32(DV * DT_BYTES),
                        UInt32(v_row_stride_elems * DT_BYTES),
                        True,
                        0,
                    )
            comptime if k_rope_dim > 0:
                _submit_k_rope_tile[
                    head_dim,
                    k_rope_dim,
                    rope_row_stride_elems,
                    kv_is_int8,
                    mx_block,
                    kv_ring,
                ](
                    pi_start,
                    pi_rows,
                    pi,
                    thread_id,
                    K_rm_addr,
                    K_rm_i8_addr,
                    Ksc_addr,
                    k_rope_ddr,
                    rope_paged_meta,
                    k_rope_sc_ddr,
                    rope_sc_paged_meta,
                    Kr_handles,
                    Krsc_handles,
                )
            # MXINT8: prime the scale ring alongside the K/V ring so the tile
            # loop only ever waits on scale descriptors, never issues them.
            comptime if mx_block > 0 and kv_scale_prefetch:
                _submit_kv_scale_tile[
                    head_dim,
                    mx_block,
                    paged,
                    kv_ring=kv_ring,
                    kv_shared=kv_shared,
                    k_rope_dim=k_rope_dim,
                    v_dim=v_dim,
                ](
                    pi_start,
                    pi_rows,
                    pi,
                    thread_id,
                    Ksc_addr,
                    Vsc_addr,
                    kv_scale_k_base,
                    kv_scale_v_base,
                    scale_paged_meta,
                    Ksc_handles,
                    Vsc_handles,
                )

    # T4 waits for HVX's Q_cr crouton convert to complete before the first
    # HMX-QK reads Q_cr. Hoisted here (once per work-item) rather than
    # gating each kvi iteration -- Q_cr is written once and read by every
    # HMX-QK. done() fires after the main loop closes.
    if is_hmx:
        _ = q_cr_ready_consumer.wait()
        comptime if debug_qk_only:
            _qk_trace[5, msg="[TRACE] T8 ACQUIRED Q CROUTON READY\n"]()

    # ==================================================================
    # MAIN LOOP -- chunked tile pipeline over KV chunks.
    #
    # OUTER loop walks KV chunks; each chunk's croutons live in one slot of
    # the CR ring (K_cr_chunk / V_cr_chunk, depth chunk_count, slot
    # c%chunk_count). ONE monotone `kvi` runs across chunks, so the
    # online-softmax state (rs, corr, O_acc, PV_cr) carries with NO
    # per-chunk reset -- a chunk is only an OUTER grouping of the kvi loop.
    #
    # Each step loads + croutonises one tile and computes the previous one, so
    # the DDR-bound K/V DMA runs under the softmax.
    #
    # `chunk_ready` (depth chunk_count) is the CR ring WAR gate: HVX reserves
    # the slot before a chunk's first convert and T4 frees it after the
    # chunk's last MMA-PV read. There is NO per-chunk rendezvous/barrier, so
    # the load-bearing epilogue barrier is NOT replicated at every chunk
    # boundary.
    # ==================================================================

    var num_chunks = ceildiv(num_kv_tiles, chunk_cap_tiles)

    # T4 runs at most one step ahead: its step needs only HVX converts and
    # softmaxes of earlier steps, so the skew cannot deadlock.
    for step in range(num_kv_tiles + 1):
        if step < num_kv_tiles:
            var kvi = step
            var chunk = kvi // chunk_cap_tiles
            var chunk_tile = kvi - chunk * chunk_cap_tiles
            var K_cr_chunk_base = K_cr_chunk_addr[chunk % chunk_count]
            var V_cr_chunk_base = V_cr_chunk_addr[chunk % chunk_count]

            # HVX reserves the CR slot (CR WAR gate) before a chunk's first
            # crouton writes it: blocks until the chunk-`chunk_count`-back last
            # CR read freed the slot (depth chunk_count). Depends only on an
            # EARLIER chunk's completed compute -> no cycle.
            if is_cvt and chunk_tile == 0:
                _ = chunk_ready_producer.wait()

            # `kvi` is the live-tile ordinal; the base takes it back to a
            # global key column.
            var kv_tile_start = _kv_tile_start[selected_block_count, _BN](
                kv_tile_base + kvi, sparse
            )
            var kv_rows = _BN
            if kv_tile_start + kv_rows > kv_len:
                kv_rows = kv_len - kv_tile_start
                # An unselected slot starts past the sequence and has no rows.
                comptime if selected_block_count > 0:
                    if kv_rows < 0:
                        kv_rows = 0

            comptime if instrumented:
                if thread_id == 0:
                    tile_ts_buf.unsafe_offset(
                        kvi * 16 + 0
                    )[] = read_cycle_counter()

            var stage = kvi % kv_ring
            var K_rm = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=K_rm_addr[stage]
            )
            var V_rm = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_rm_addr[stage]
            )
            var K_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=K_cr_chunk_base
                + chunk_tile * K_CR_TILE_BYTES
            )
            var V_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_cr_chunk_base
                + chunk_tile * V_CR_TILE_BYTES
            )
            # int8-KV ring slots for this stage (widened into K_rm/V_rm by
            # `_convert`); dangling addresses on the fp16 path, never read.
            var K_rm_i8 = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=K_rm_i8_addr[stage]
            )
            var V_rm_i8 = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_rm_i8_addr[stage]
            )
            # MXINT8 per-block scale tiles for this stage (filled by `_load`,
            # read by `_convert`'s per-block widen). Dangling when mx_block ==
            # 0.
            var Ksc = Pointer[Float16, MutUnsafeAnyOrigin](
                unsafe_from_address=Ksc_addr[stage]
            )
            var Vsc = Pointer[Float16, MutUnsafeAnyOrigin](
                unsafe_from_address=Vsc_addr[stage]
            )

            # Stage: load (T4 DMA wait + hoist next tile's DMA).
            if is_dma:
                _load[
                    head_dim,
                    kv_row_stride_elems,
                    _BN,
                    paged,
                    kv_is_int8=kv_is_int8,
                    mx_block=mx_block,
                    scale_prefetch=kv_scale_prefetch,
                    debug_qk_only=debug_qk_only,
                    kv_ring=kv_ring,
                    kv_prefetch=kv_prefetch,
                    kv_shared=kv_shared,
                    v_dim=v_dim,
                    v_row_stride_elems=v_row_stride_elems,
                    k_rope_dim=k_rope_dim,
                    rope_row_stride_elems=rope_row_stride_elems,
                    sparse_kv=sparse_kv,
                    kv_page_size=kv_page_size,
                    selected_block_count=selected_block_count,
                    sparse_physical=sparse_physical,
                    sparse_two_bases=sparse_two_bases,
                    sparse_resident=sparse_resident,
                    MapT=MapT,
                ](
                    K_rm_addr,
                    V_rm_addr,
                    K_handles,
                    V_handles,
                    Ksc_handles,
                    Vsc_handles,
                    Kr_handles,
                    Krsc_handles,
                    k_head_ddr,
                    v_head_ddr,
                    stage,
                    kvi,
                    kv_rows,
                    kv_len,
                    num_kv_tiles,
                    thread_id,
                    paged_meta,
                    kv_rm_producer,
                    K_rm_i8_addr,
                    V_rm_i8_addr,
                    Ksc_addr,
                    Vsc_addr,
                    kv_scale_k_base,
                    kv_scale_v_base,
                    scale_paged_meta,
                    kv_tile_base,
                    k_rope_ddr=k_rope_ddr,
                    rope_paged_meta=rope_paged_meta,
                    k_rope_sc_ddr=k_rope_sc_ddr,
                    rope_sc_paged_meta=rope_sc_paged_meta,
                    sparse=sparse,
                    kv_resident_on=kv_resident_on,
                )

            # Stage: convert (HVX K/V pad + intra-HVX sync + crouton convert)
            # into chunk-resident CR slot c%chunk_count. On the int8 path
            # `_convert` first widens the int8 rings into K_rm/V_rm.
            @__llvm_metadata(`llvm.hexagon_hvx`)
            @__allow_legacy_any_origin_fields
            def _hvx_convert() {
                imm K_rm,
                imm V_rm,
                imm K_cr,
                imm V_cr,
                var kv_rows,
                var kvi,
                var team_tid,
                imm qk_dims,
                imm pv_dims,
                imm cvt_syncpoint,
                imm tile_ts_buf,
                imm kv_rm_consumer,
                imm K_rm_i8,
                imm V_rm_i8,
                imm int8_dequant,
                imm int8_deq_v,
                imm Ksc,
                imm Vsc,
                imm perchan_k,
                imm perchan_v,
            }:
                _convert[
                    dtype,
                    head_dim,
                    _BN,
                    instrumented,
                    kv_is_int8=kv_is_int8,
                    mx_block=mx_block,
                    kv_shared=kv_shared,
                    int8_sc_hoist=int8_sc_hoist,
                    int8_aligned_loads=int8_aligned_loads,
                    int8_fused=int8_fused,
                    int8_own_pack=int8_own_pack,
                    int8_shared_builder=int8_shared_builder,
                    kv_is_perhead_int8=kv_is_perhead_int8,
                    kv_is_perchan_int8=kv_is_perchan_int8,
                    debug_qk_only=debug_qk_only,
                    kv_ring=kv_ring,
                    kv_prefetch=kv_prefetch,
                    v_dim=v_dim,
                ](
                    K_rm,
                    V_rm,
                    K_cr,
                    V_cr,
                    kv_rows,
                    kvi,
                    team_tid,
                    qk_dims.weight,
                    pv_dims.weight,
                    cvt_syncpoint,
                    tile_ts_buf,
                    kv_rm_consumer,
                    K_rm_i8,
                    V_rm_i8,
                    int8_dequant,
                    int8_deq_v,
                    Ksc,
                    Vsc,
                    perchan_k,
                    perchan_v,
                )

            comptime if sparse_resident:
                var tile_ids = paged_meta.sparse_rows.unsafe_offset(
                    kv_tile_start
                )

                if is_cvt and kv_resident_on:
                    _copy_resident_rows[D, _BN](
                        K_rm, kv_resident, tile_ids, kv_rows, team_tid
                    )
            if is_cvt:
                _hvx_convert()

            # Four HVX acks publish tile kvi's crouton (each `done()` fences it
            # with `_syncht`); T4's paired wait gates the MMA-QK that reads
            # it. A chunk's last convert also counts its CR slot produced so
            # T4's WAR release of it (the next chunk's first MMA-PV) balances.
            if is_cvt:
                convert_ready_producer.done()
                if chunk_tile == chunk_cap_tiles - 1 or kvi == num_kv_tiles - 1:
                    chunk_ready_producer.done()

        if step > 0:
            var kvi = step - 1
            var chunk = kvi // chunk_cap_tiles
            var chunk_tile = kvi - chunk * chunk_cap_tiles
            var kv_tile_start = _kv_tile_start[selected_block_count, _BN](
                kv_tile_base + kvi, sparse
            )
            var K_cr = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=K_cr_chunk_addr[chunk % chunk_count]
                + chunk_tile * K_CR_TILE_BYTES
            )

            # Team B takes the `O_acc_cr` WAR slot + zero-fills, once per
            # work-item, before `_deferred_phase_c` (the first `O_acc` toucher)
            # and not ahead of the first tile's load (see `_prologue_sfm`).
            comptime if FA_HVX_TEAMS_DISJOINT and not debug_qk_only:
                if is_sfm and kvi == 0:
                    _o_acc_init_sfm[v_dim, N_Q](
                        q_ctx, team_tid, o_acc_ready_producer
                    )
            if is_hmx:
                _ = convert_ready_consumer.wait()
                convert_ready_consumer.done()
                comptime if debug_qk_only:
                    _qk_trace[
                        9, msg="[TRACE] T8 ACQUIRED K/V CONVERT READY\n"
                    ]()
            # Per-tile all-HVX rendezvous (HMX/DMA role absent). Load-bearing:
            # the compute pipes gate readiness/WAR through a SHARED counter //
            # num_{producers,consumers} while the ring slot is `kvi % *_STAGES`.
            # That ack accounting is exact ONLY while all HVX threads co-process
            # each tile within ring depth (SP/PV_STAGES == 4). Without this
            # per-tile resync the threads drift; once drift exceeds ring depth
            # (chunk > 4 tiles) a thread reads (or the producer overwrites) a
            # slot holding a DIFFERENT tile's S/P/PV -> nondeterministic wrong
            # output. Inherent join of the co-processed softmax, not a timing
            # nudge.
            comptime if FA_PIPE_LOCKSTEP:
                if is_sfm:
                    qaic_sync_threads[long_pause=True](
                        sfm_syncpoint, Int32(FA_NUM_SFM_HVX)
                    )

            var sp_stage = kvi % SP_STAGES

            # Stage: mma_qk (T4 HMX-QK) reads this tile's K_cr.
            # HMX-thread (T4) QK-region start: slot 8 brackets the whole
            # _mma_qk (S-slot back-pressure wait + Q*K^T). Slots 8/9/15 are
            # T4's own PCYCLE timeline (same core clock as the HVX-T0 slots),
            # so HMX-vs-HVX overlap vs serialization is directly readable.
            comptime if instrumented:
                if is_hmx:
                    tile_ts_buf.unsafe_offset(
                        kvi * 16 + 8
                    )[] = read_cycle_counter()
            if is_hmx:
                _mma_qk[
                    N_Q,
                    debug_qk_only=debug_qk_only,
                    skip_empty=rows_per_pos > 1,
                ](
                    q_ctx,
                    sp_stage,
                    K_cr,
                    qk_dims,
                    qk_done_producer,
                    n_live_q,
                )
                comptime if debug_qk_only:
                    _qk_trace[
                        11, msg="[TRACE] T8 QK RETURNED AND PUBLISHED\n"
                    ]()

            # HMX-thread (T4) QK-region end: 9 - 8 = S-slot back-pressure
            # wait + the QK matmul (T4-local, no HVX dependency at QK).
            comptime if instrumented:
                if is_hmx:
                    tile_ts_buf.unsafe_offset(
                        kvi * 16 + 9
                    )[] = read_cycle_counter()

            comptime if instrumented:
                if thread_id == 0:
                    tile_ts_buf.unsafe_offset(
                        kvi * 16 + 3
                    )[] = read_cycle_counter()

            # Stage: deferred Phase-C (HVX, kvi > 1 only). Reads per-Q PV_cr /
            # corr (carried across chunks), NOT the chunk CR ring.

            if is_sfm and kvi > 1:
                _deferred_phase_c[v_dim, N_Q](
                    q_ctx,
                    kvi,
                    q_rows_arr,
                    team_tid,
                    pv_done_consumer,
                )

            if is_sfm:
                # Stage: softmax (HVX).
                _softmax[
                    N_Q,
                    _BN,
                    local_window,
                    lazy_rescale_threshold,
                    causal,
                    instrumented,
                    debug_qk_only=debug_qk_only,
                    rows_per_pos=rows_per_pos,
                ](
                    q_ctx,
                    sm,
                    sp_stage,
                    team_tid,
                    scale,
                    kv_len,
                    kv_tile_start,
                    kvi,
                    q_global_base_arr,
                    q_rows_arr,
                    tile_ts_buf,
                    sp_done_producer,
                    qk_done_consumer,
                )

            # TEMPORARY one-tile finalize probe. `_mma_pv` consumes the complete
            # Team-B P-ready handoff and publishes `pv_done`; Team B then
            # consumes PV, normalizes/finalizes O-acc, and stops before Team-A
            # writeback.
            comptime if debug_qk_only:
                if num_kv_tiles == 1:
                    if is_hmx:
                        var V_cr_current = Pointer[UInt8, MutUnsafeAnyOrigin](
                            unsafe_from_address=V_cr_chunk_addr[
                                chunk % chunk_count
                            ]
                            + chunk_tile * V_CR_TILE_BYTES
                        )
                        _mma_pv[v_dim, N_Q, skip_empty=rows_per_pos > 1](
                            q_ctx,
                            sp_stage,
                            kvi % PV_STAGES,
                            V_cr_current,
                            pv_dims,
                            sp_done_consumer,
                            pv_done_producer,
                            n_live_q,
                        )
                        pv_last_producer.done()
                        q_cr_ready_consumer.done()
                        chunk_ready_consumer.done()
                        _qk_trace[
                            13, msg="[TRACE] T8 PV RETURNED AND PUBLISHED\n"
                        ]()
                    if is_sfm:
                        _ = pv_last_consumer.wait()
                        _finalize_hvx[v_dim, N_Q, has_sink=has_sink](
                            q_ctx,
                            num_kv_tiles,
                            q_rows_arr,
                            team_tid,
                            pv_done_consumer,
                        )
                        pv_last_consumer.done()
                        o_acc_ready_producer.done()
                        # Keep all producers in the same pipe epoch. Without
                        # this, one thread can enter the next work-item and
                        # contribute twice to the shared produced counter.
                        comptime if FA_PIPE_LOCKSTEP:
                            qaic_sync_threads[long_pause=True](
                                sfm_syncpoint, Int32(FA_NUM_SFM_HVX)
                            )
                        if team_tid == 0:
                            _qk_trace[
                                14, msg="[TRACE] TEAM B FINALIZED O ACC\n"
                            ]()
                    if is_cvt:
                        _convert_to_rm[v_dim, N_Q](
                            q_ctx,
                            q_rows_arr,
                            team_tid,
                            o_rm_ready_producer,
                            work_item_done_consumer,
                            o_acc_ready_consumer,
                        )
                        # Do not let a fast consumer acknowledge the previous
                        # depth-1 slot again from the next work-item.
                        comptime if FA_PIPE_LOCKSTEP:
                            qaic_sync_threads[long_pause=True](
                                cvt_syncpoint, Int32(FA_NUM_HVX)
                            )
                    if is_hmx:
                        _store[v_dim, o_row_stride_elems, N_Q](
                            q_ctx,
                            q_tile_start_arr,
                            q_rows_arr,
                            thread_id,
                            o_rm_ready_consumer,
                            work_item_done_producer,
                        )
                        _qk_trace[15, msg="[TRACE] T8 OUTPUT DMA COMPLETED\n"]()
                    return

            # Deferred MMA-PV(kvi-1): tile kvi-1's crouton lives in chunk
            # (kvi-1)//chunk_cap_tiles. At a chunk boundary that is the
            # PREVIOUS chunk's slot, still live under ring depth chunk_count;
            # otherwise this chunk's own slot. kvi==0
            # computes an in-bounds unused pointer (MMA-PV is `kvi > 0`
            # guarded).
            var prev_sp_stage_var = (kvi - 1) % SP_STAGES
            var prev_chunk = (kvi - 1) // chunk_cap_tiles
            var V_cr_prev = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_cr_chunk_addr[prev_chunk % chunk_count]
                + ((kvi - 1) - prev_chunk * chunk_cap_tiles) * V_CR_TILE_BYTES
            )

            # Stage: mma_pv(kvi-1) (T4 HMX-PV, only when kvi > 0).
            if is_hmx and kvi > 0:
                _mma_pv[v_dim, N_Q, skip_empty=rows_per_pos > 1](
                    q_ctx,
                    prev_sp_stage_var,
                    (kvi - 1) % PV_STAGES,
                    V_cr_prev,
                    pv_dims,
                    sp_done_consumer,
                    pv_done_producer,
                    n_live_q,
                )

            # HMX-thread (T4) PV-region end: 15 - 9 spans the sp_done wait
            # (T4 idle until HVX softmax publishes P) + P*V. A large 15-9 vs
            # the pure QK cost (9-8) is the HMX-waits-on-HVX overlap failure
            # this profile is built to catch.
            comptime if instrumented:
                if is_hmx and kvi > 0:
                    tile_ts_buf.unsafe_offset(
                        kvi * 16 + 15
                    )[] = read_cycle_counter()

            # Free the previous chunk's CR slot: its last crouton read is the
            # deferred MMA-PV just issued for this chunk's first tile.
            # (num_chunks-1) such dones fire across chunk boundaries; the
            # N-th (last chunk) fires in the epilogue.
            if is_hmx and chunk_tile == 0 and chunk > 0:
                chunk_ready_consumer.done()

            comptime if instrumented:
                if thread_id == 0:
                    tile_ts_buf.unsafe_offset(
                        kvi * 16 + 4
                    )[] = read_cycle_counter()
                    tile_ts_buf.unsafe_offset(
                        kvi * 16 + 5
                    )[] = read_cycle_counter()

    # Degenerate work-item (num_kv_tiles == 0 -> num_chunks == 0): the chunk
    # loop never ran, so Team B has not taken the `o_acc_ready` slot it
    # unconditionally releases in the epilogue below. Take it here to keep the
    # acquire/release pair balanced -- an unbalanced producer would let a later
    # work-item's fill race Team A's read instead of hanging.
    comptime if FA_HVX_TEAMS_DISJOINT:
        if is_sfm and num_chunks == 0:
            _o_acc_init_sfm[v_dim, N_Q](q_ctx, team_tid, o_acc_ready_producer)

    # ==================================================================
    # EPILOGUE
    #
    # Flow (per role):
    #   T4     (is_hmx): q_cr_ready.done → last HMX-PV → (skip HVX blocks) →
    #                    _store (DMA-out).
    #   Team B (is_sfm): _finalize_hvx (fused rescale + final add + normalize)
    #                    → sfm_sync (4-thread fence) → o_acc_ready.done.
    #   Team A (is_cvt): o_acc_ready.wait → cvt_sync → _convert_to_rm
    #                    (crouton→row-major writeback + work_item_done wait).
    # ==================================================================

    # T4: release Q_cr, then dispatch the last HMX-PV directly (writes
    # PV[last_kvi] into PV_cr[last_kvi % PV_STAGES], reading
    # P[last_kvi % SP_STAGES]). This is the N-th sp_done consume of the
    # call; `_mma_pv` fully encapsulates sp_done + pv_done wait/done. Its
    # V_cr comes from the LAST chunk's CR slot; after it, T4 frees that slot
    # with the final `chunk_ready_consumer.done()` (the N-th of num_chunks,
    # balancing the num_chunks producer chunks).
    if is_hmx:
        q_cr_ready_consumer.done()
        if num_kv_tiles > 0:
            var last_kvi = num_kv_tiles - 1
            var last_sp_stage = last_kvi % SP_STAGES
            var last_chunk = last_kvi // chunk_cap_tiles
            var V_cr_last = Pointer[UInt8, MutUnsafeAnyOrigin](
                unsafe_from_address=V_cr_chunk_addr[last_chunk % chunk_count]
                + (last_kvi - last_chunk * chunk_cap_tiles) * V_CR_TILE_BYTES
            )
            _mma_pv[v_dim, N_Q, skip_empty=rows_per_pos > 1](
                q_ctx,
                last_sp_stage,
                last_kvi % PV_STAGES,
                V_cr_last,
                pv_dims,
                sp_done_consumer,
                pv_done_producer,
                n_live_q,
            )
            chunk_ready_consumer.done()
            # Signal T4's post-loop HMX-PV(last_kvi) produce is complete.
            # `_mma_pv`'s trailing `pv_done_producer.done()` already issued
            # the `syncht` that drains T4's HMX store of
            # PV_cr[last_kvi % PV_STAGES] to VTCM (V68 PRM syncht: "all
            # outstanding memory operations ... are completed"); this
            # `done()` publishes that completion to the 4 HVX threads via
            # the pipe's release-store of `produced`.
            pv_last_producer.done()

    # HVX: fused finalize (rescale + final add + normalize in one pass over
    # O_acc). The last-PV read is ordered by the `pv_last` handshake, NOT by
    # `_finalize_hvx`'s own `pv_done` waits (those only require produced >=
    # num_kv_tiles - 1, so they do not gate T4's post-loop produce of the
    # PV_cr[last_kvi] slot finalize reads). `pv_last_consumer.wait()` blocks
    # until T4's `pv_last_producer.done()` lands, i.e. after the last HMX-PV
    # store + its `syncht` -- the SAME syncht+release/acquire ordering the
    # main-loop `_deferred_phase_c` reads rely on for every non-last PV tile,
    # so the epilogue needs no HVX<->HMX barrier. The `sfm_sync` after the
    # `o_acc_ready` publish keeps all Team-B threads in the same pipe epoch; the
    # O_acc writeback is fenced against Team A's read by the `o_acc_ready`
    # handoff below, NOT by a barrier -- the two teams must never share one.
    # Single-team arches keep the pre-team shape exactly: ONE `qaic_sync` (the
    # `sfm_syncpoint` below; the `cvt_syncpoint` one is skipped, as the same
    # four threads already rendezvoused) and no `o_acc_ready` traffic.
    @__llvm_metadata(`llvm.hexagon_hvx`)
    def _hvx_finalize() {
        ref q_ctx,
        var num_kv_tiles,
        ref q_rows_arr,
        var team_tid,
        imm pv_done_consumer,
    }:
        _finalize_hvx[
            v_dim, N_Q, normalize=not kv_split_partial, has_sink=has_sink
        ](
            q_ctx,
            num_kv_tiles,
            q_rows_arr,
            team_tid,
            pv_done_consumer,
        )

    if is_sfm:
        if num_kv_tiles > 0:
            _ = pv_last_consumer.wait()
        _hvx_finalize()
        if num_kv_tiles > 0:
            pv_last_consumer.done()
        comptime if FA_HVX_TEAMS_DISJOINT:
            o_acc_ready_producer.done()
        # QaicPipelineSync counts aggregate acknowledgements, not per-thread
        # identities. Keep Team B in one work-item epoch until every producer
        # has published exactly once.
        comptime if FA_PIPE_LOCKSTEP:
            qaic_sync_threads[long_pause=True](
                sfm_syncpoint, Int32(FA_NUM_SFM_HVX)
            )

    # Team A: crouton->row-major writeback of the O_acc Team B just finalized.
    # `_convert_to_rm`'s own `o_acc_ready_consumer.wait()` is the cross-team
    # acquire. The `cvt_sync` after the conversion keeps Team A's shared-counter
    # acknowledgements in the same work-item epoch.
    if is_cvt:
        _convert_to_rm[v_dim, N_Q, partial_export=kv_split_partial](
            q_ctx,
            q_rows_arr,
            team_tid,
            o_rm_ready_producer,
            work_item_done_consumer,
            o_acc_ready_consumer,
            xch_out,
            xch_slot_f32,
        )
        # Keep Team A in one work-item epoch until every consumer has released
        # the shared scratch buffers exactly once.
        comptime if FA_HVX_TEAMS_DISJOINT and FA_PIPE_LOCKSTEP:
            qaic_sync_threads[long_pause=True](cvt_syncpoint, Int32(FA_NUM_HVX))

    # T4: DMA O_rm out to DDR. Waits on `o_rm_ready` fired by HVX's
    # `_convert_to_rm` above; fires `work_item_done` to close the tile.
    if is_hmx:
        _store[v_dim, o_row_stride_elems, N_Q, skip_dma=kv_split_partial](
            q_ctx,
            q_tile_start_arr,
            q_rows_arr,
            thread_id,
            o_rm_ready_consumer,
            work_item_done_producer,
        )
