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

from qaic_max.backend import _is_qaic
from qaic_max.target import HVX_VECTOR_SIZE
from std.math import max
from std.memory import bitcast
from std.sys import size_of
from std.utils.numerics import min_or_neg_inf

from ..softmax.only_softmax import OnlineState
from ..softmax.exp import exp_approx, pred
from ..softmax.reduce import reduce_max, reduce_add
from ..utils import (
    _HVX_WORDS,
    extract_word,
    fmac_sf_hf,
    read_cycle_counter,
    splat_word_hf,
)


# Crouton layout (V81 manual Figure 4, pp. 20-21):
#   32x32 fp16 crouton = 2 KB = 16 HVX vectors x 128 B
#   per 128 B vector: 2 spatials x 32 channels, interleaved
#     [c0_sp0, c0_sp1, c1_sp0, c1_sp1, ..., c31_sp0, c31_sp1]
#   for (spatial r_in_cr, channel c_in_cr):
#     fp16_offset = (r_in_cr // 2) * 64 + c_in_cr * 2 + (r_in_cr % 2)
# BM x BN buffer: channel croutons stride-inner (cr_index = s_cr * (BN/32) + c_cr).


@inline(.always)
def _crouton_elem_offset[BN: Int](r: Int, c: Int) -> Int:
    var s_cr, r_in_cr = divmod(r, 32)
    var c_cr, c_in_cr = divmod(c, 32)
    var cr_index = s_cr * (BN // 32) + c_cr
    var in_cr = (r_in_cr // 2) * 64 + c_in_cr * 2 + (r_in_cr % 2)
    return cr_index * 1024 + in_cr


# Every crouton access below is a width=64 spatial PAIR at
# `_crouton_pair_offset`, whose element offset is `cr_index * 1024 +
# spatial_pair * 64` -- a multiple of 64 elements. The crouton bases are
# `VTCMAllocator` allocations aligned to `HMX_ALIGNMENT`, so as long as 64
# elements is a whole number of HVX vectors the access is vector-aligned and
# can say so:
# `Pointer.load[width=]` otherwise defaults to `align_of[dtype]()`, 2 bytes for
# fp16, and lowers to `vmemu` plus a `valign` that shifts by zero.
comptime _CROUTON_PAIR_ELEMS: Int = 64


@inline(.always)
def _assert_pair_vector_aligned[dtype: DType]():
    """Fails the build on a dtype where the width=64 pair is not HVX-aligned."""
    comptime assert (
        _CROUTON_PAIR_ELEMS * size_of[Scalar[dtype]]() % HVX_VECTOR_SIZE == 0
    ), "crouton pair store: 64 elements must be a whole number of HVX vectors"


# Offset of the 64-element block holding spatial-pair (row // 32, (row % 32) // 2)
# in channel-crouton col_vec.
# Keeps `divmod` deliberately: the shift/mask form trips a Hexagon
# SelectionDAG legalization assert ("Unexpected illegal type") in the
# head_dim=512 FA instantiation. `_msa_pair_offset` in msa_prefill.mojo is
# the shift/mask form, validated at the MSA geometries.
@inline(.always)
def _crouton_pair_offset[BN: Int](row: Int, col_vec: Int) -> Int:
    var s_cr, r_in_cr = divmod(row, 32)
    var spatial_pair = r_in_cr // 2
    var cr_index = s_cr * (BN // 32) + col_vec
    return cr_index * 1024 + spatial_pair * 64


def load_crouton_row_vec[
    dtype: DType, BM: Int, BN: Int
](
    crouton_base: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    row: Int,
    col_vec: Int,
) -> SIMD[dtype, 32]:
    """Loads 32 channels of `row` from channel crouton `col_vec`."""
    _assert_pair_vector_aligned[dtype]()
    var pair_off = _crouton_pair_offset[BN](row, col_vec)
    var parity = row & 1
    var pair = crouton_base.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
        pair_off
    )
    var ev, od = pair.deinterleave()
    if parity == 0:
        return ev
    return od


def store_crouton_row_vec[
    dtype: DType, BM: Int, BN: Int
](
    crouton_base: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    row: Int,
    col_vec: Int,
    value: SIMD[dtype, 32],
):
    """Inverse of load_crouton_row_vec."""
    _assert_pair_vector_aligned[dtype]()
    var pair_off = _crouton_pair_offset[BN](row, col_vec)
    var parity = row & 1
    var pair = crouton_base.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
        pair_off
    )
    var ev, od = pair.deinterleave()
    if parity == 0:
        ev = value
    else:
        od = value
    var merged = ev.interleave(od)
    crouton_base.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
        pair_off, merged
    )


@inline(.always)
def _max_scan_vec[
    dtype: DType, local_window: Int = 0
](mut st: OnlineState[dtype, 1], vec: SIMD[dtype, 32]):
    """Folds vec's max into st.max. Leaves st.sum untouched.

    Used by update_and_write_p's pass 1 (max-scan only). Pass 2
    recomputes row_p_sum directly against the merged max, so st.sum
    here is intentionally not updated.

    `local_window > 0` enables a sliding-window early-return when the
    entire vec is -inf — avoids poisoning new_max with the sentinel.
    """
    var v_max = SIMD[dtype, 1](reduce_max(vec)[0])
    comptime if local_window > 0:
        if v_max[0] == min_or_neg_inf[dtype]():
            return
    st.max = max(st.max, v_max)


# The row reductions below cross into a general register exactly once, and as
# a bit pattern. The obvious spelling, `SIMD[dtype, 1](reduce_max(v)[0])`,
# lands the result in an fp16 scalar, so every later use of it pays
# `__extendhfsf2`; writing the widen in the vector domain does not help,
# because LLVM canonicalises the lane extract plus widen straight back into
# that libcall. Converting the row's lanes to fp32 FIRST is a native `vcvt`,
# the reduction is then native `sf` arithmetic, and `extract_word` moves word 0
# to a general register with no conversion at all.
#
# 32 fp16 lanes widen to exactly one HVX vector of fp32, which is the width
# `extract_word` indexes; a 64-lane caller folds its two halves first.


@inline(.always)
def _word0_sf(v: SIMD[FA_STATE_DTYPE, 32]) -> Scalar[FA_STATE_DTYPE]:
    # `extract_word` is an HVX intrinsic. This struct is also compiled for the
    # host, by the softmax unit test, where there is no scalar-fp16 penalty to
    # dodge and no instruction to select -- so read lane 0 directly there. Both
    # spellings return the same value.
    comptime if _is_qaic():
        return bitcast[FA_STATE_DTYPE, 1](
            SIMD[.int32, 1](extract_word[0](bitcast[.int32, _HVX_WORDS](v)))
        )
    else:
        return v[0]


@inline(.always)
def _row_max_sf[dtype: DType](v: SIMD[dtype, 32]) -> Scalar[FA_STATE_DTYPE]:
    """Row maximum, in fp32.

    Exact: fp16 -> fp32 is lossless and monotone, so reducing after the
    convert gives the same maximum as reducing before it.
    """
    return _word0_sf(reduce_max(v.cast[FA_STATE_DTYPE]()))


@inline(.always)
def _row_sum_sf[dtype: DType](v: SIMD[dtype, 32]) -> Scalar[FA_STATE_DTYPE]:
    """Row sum, in fp32.

    NOT bit-identical to summing in fp16 and widening the result: the fold
    runs at higher precision, so it is strictly more accurate but a different
    value. Gated with a tolerance rather than bit equality.
    """
    return _word0_sf(reduce_add(v.cast[FA_STATE_DTYPE]()))


@inline(.always)
def _hp_first_owned_pair(thread_id: UInt32, head_idx: Int, nhvx: Int) -> Int:
    """First crouton spatial-pair index owned by `thread_id` under the
    head+pair softmax partition `owner(head_idx, sp) = (head_idx + sp) % nhvx`.

    Owned pairs are `sp0, sp0 + nhvx, sp0 + 2*nhvx, ...` (stride `nhvx`). At a
    full Q-tile every thread owns `BM / (2*nhvx)` pairs -- load-balanced
    identically to the legacy contiguous M-row split. At low q (few real rows
    per head) the `head_idx` offset spreads each head's handful of real pairs
    across distinct threads, so all `nhvx` HVX threads stay busy instead of
    piling every head's work on thread 0. Applied CONSISTENTLY across
    `_prologue_hvx` (rs/O_acc init), softmax, `_deferred_phase_c`, and
    `_finalize_hvx`, so per-`(head, row)` state stays on ONE thread end to end
    -- program order carries the ordering, no new cross-thread barrier.
    """
    return (Int(thread_id) + nhvx - (head_idx % nhvx)) % nhvx


# dtype of the per-row running online-softmax state (m, l).
#
# P and S stay in the kernel dtype -- they are HVX vector traffic, where fp16 is
# native and halves the VTCM footprint. The running state is different:
# it is only ever touched by width-1 scalar code in the cross-tile merge, and
# this generation has hardware scalar fp32 but no scalar fp16, so every fp16
# operation there lowers to `__extendhfsf2` / op / `__truncsfhf2` library
# calls. Holding (m, l) in fp32 makes that chain native scalar arithmetic and
# leaves exactly two conversions per row per tile: the new_max broadcast and
# the corr store, both of which genuinely need the vector dtype.
#
# It also removes a numerical liability: under a non-zero
# `lazy_rescale_threshold` the running sum is deliberately over-scaled by up
# to exp(threshold) (245x at 5.5), which is a real fraction of fp16's range.
comptime FA_STATE_DTYPE: DType = DType.float32

# dtype of the running output `O_acc` and its final normalize, in both
# multi-row bodies (the HVX decode kernel is fp32 throughout). It carries the
# same lazy over-scaling as the running sum, and a long-context row whose query
# matches many near-identical keys sums its unnormalized numerator past fp16's
# 65504. Each HMX P.V tile still lands in the kernel dtype and is widened on
# the add.
#
# The add is one `fmac_sf_hf` (`V6_vmpy_sf_hf_acc`) against a splat of 1.0,
# where the generic fp16 -> fp32 cast and add cost a widening qf32 multiply, two
# qf32 converts, a `vshuff` and two adds; the product by 1.0 is exact. The MAC
# writes the even fp16 lanes to the low vector of its fp32 pair and the odd
# lanes to the high one, and a crouton pair interleaves its two rows lane by
# lane, so `O_acc` is kept in that order: the 64 fp32 at `_crouton_pair_offset`
# are the even row's 32 channels, then the odd row's. The per-row rescale then
# needs no deinterleave, and reading a row back is one aligned vector
# (`_o_acc_row_offset`).
comptime FA_O_ACC_DTYPE: DType = DType.float32

# Caps `sink - max` so the sink term stays finite in fp32: a partial that saw
# no keys carries max -1.0e30, and a padding row's max is -inf.
comptime _SINK_EXP_CAP: Float32 = 80.0


@inline(.always)
def head_sink[
    dtype: DType, //, has_sink: Bool
](sinks: Pointer[Scalar[dtype], MutUnsafeAnyOrigin], h: Int) -> Float32:
    """Reads head `h`'s sink logit, or 0 (never used) without sinks."""
    comptime if has_sink:
        return Float32(sinks.unsafe_offset(h)[])
    return Float32(0)


@inline(.always)
def sink_denominator_term(sink: Float32, row_max: Float32) -> Float32:
    """Returns an attention sink's share of a softmax denominator.

    A sink is one more logit with no value row, so it only adds
    `exp(sink - row_max)` to a denominator held in units of `exp(row_max)`.
    That holds for a lazily rescaled (stale) `row_max` too, since the
    numerator and denominator share its units.

    Args:
        sink: The head's sink logit, in the scaled-score domain.
        row_max: The max the denominator is relative to.

    Returns:
        The term to add to the denominator.
    """
    var d = sink - row_max
    if d > _SINK_EXP_CAP:
        d = _SINK_EXP_CAP
    return exp_approx(d)[0]


@inline(.always)
def _o_acc_add_pv[
    dtype: DType, //
](
    acc: SIMD[FA_O_ACC_DTYPE, 64],
    pv: SIMD[dtype, 64],
    one: SIMD[dtype, 64],
) -> SIMD[FA_O_ACC_DTYPE, 64]:
    """Returns `acc + pv` for one crouton pair, in the `O_acc` lane order.

    `one` is `_o_acc_one()`, hoisted by the caller.
    """
    comptime assert (
        FA_O_ACC_DTYPE == DType.float32
    ), "the O_acc accumulate is the fp32 += fp16 * fp16 MAC"
    return fmac_sf_hf[width=64](acc, pv, one)


@inline(.always)
def _o_acc_one[dtype: DType]() -> SIMD[dtype, 64]:
    """Returns 1.0 in every lane, the `_o_acc_add_pv` multiplier."""
    comptime assert dtype == DType.float16, "P.V tiles are fp16"
    return bitcast[dtype, 64](splat_word_hf(Int32(0x3C003C00)))


@inline(.always)
def _o_acc_scale_rows(
    acc: SIMD[FA_O_ACC_DTYPE, 64],
    even_row_scale: SIMD[FA_O_ACC_DTYPE, 32],
    odd_row_scale: SIMD[FA_O_ACC_DTYPE, 32],
) -> SIMD[FA_O_ACC_DTYPE, 64]:
    """Scales the two rows of an `O_acc` crouton pair by their own factors."""
    var even_row = acc.slice[32]() * even_row_scale
    var odd_row = acc.slice[32, offset=32]() * odd_row_scale
    return even_row.join(odd_row)


@inline(.always)
def _o_acc_row_offset[D: Int](row: Int, col_vec: Int) -> Int:
    """Element offset of `row`'s 32 channels of `col_vec` in `O_acc`."""
    return _crouton_pair_offset[D](row, col_vec) + 32 * (row & 1)


# Column vectors per load-then-store group in `_o_acc_update_two_tiles`.
comptime _O_ACC_TWO_TILE_GROUP: Int = 1


@inline(.always)
def _o_acc_update_two_tiles[
    dtype: DType, //, D: Int, scale_first: Bool, scale_second: Bool
](
    o_acc_p: Pointer[Scalar[FA_O_ACC_DTYPE], MutUnsafeAnyOrigin],
    pv_first_p: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    pv_second_p: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    even_row: Int,
    one: SIMD[dtype, 64],
    first_even_scale: SIMD[FA_O_ACC_DTYPE, 32],
    first_odd_scale: SIMD[FA_O_ACC_DTYPE, 32],
    second_even_scale: SIMD[FA_O_ACC_DTYPE, 32],
    second_odd_scale: SIMD[FA_O_ACC_DTYPE, 32],
):
    """Folds two P.V crouton pairs into `O_acc` at `even_row`, over all
    `D // 32` column vectors:
    `O_acc = ((O_acc + PV_first) * c_first + PV_second) * c_second`.

    These are the roundings of two single-tile updates in the same order; the
    fp32 intermediate stays in registers instead of going through VTCM, so per
    tile the update loads and stores as many bytes as an fp16 accumulator
    does. `scale_first` / `scale_second` False skip a correction that is
    exactly 1.
    """
    comptime d_col_vecs = D // 32
    comptime group = _O_ACC_TWO_TILE_GROUP if (
        d_col_vecs % _O_ACC_TWO_TILE_GROUP == 0
    ) else 1
    comptime for g in range(d_col_vecs // group):
        var sums = Array[SIMD[FA_O_ACC_DTYPE, 64], group](uninitialized=True)
        comptime for j in range(group):
            var pair_off = _crouton_pair_offset[D](even_row, g * group + j)
            var acc = _o_acc_add_pv(
                o_acc_p.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                    pair_off
                ),
                pv_first_p.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                    pair_off
                ),
                one,
            )
            comptime if scale_first:
                acc = _o_acc_scale_rows(acc, first_even_scale, first_odd_scale)
            acc = _o_acc_add_pv(
                acc,
                pv_second_p.unsafe_load[width=64, alignment=HVX_VECTOR_SIZE](
                    pair_off
                ),
                one,
            )
            comptime if scale_second:
                acc = _o_acc_scale_rows(
                    acc, second_even_scale, second_odd_scale
                )
            sums[j] = acc
        comptime for j in range(group):
            o_acc_p.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                _crouton_pair_offset[D](even_row, g * group + j), sums[j]
            )


# Shape of the per-row softmax inner loop. Both switches are numerically exact:
# they reassociate a max and a sum -- both exact, order-independent operations
# -- and change the lane width of lanewise work. Neither adds or removes a
# rounding step, so P, corr and the running state stay bit-identical
# (`test_fa_softmax_arms_bitident` gates this).
#
# FOLD_ROW_MAX folds pass 1's cross-lane maximum to ONCE per row: keep a
# lanewise running vector max across the row's column vectors, then take a
# single `reduce_max` butterfly and a single lane-0 extract, instead of a
# butterfly plus a width-1 `max` per column vector. What goes away is
# `num_col_vecs - 1` reduction trees and EVERY width-1 fp16 `max` -- each of
# which lowers to an `__extendhfsf2` / `sfmax` / `__truncsfhf2` library chain,
# the same scalar-fp16 tax that motivated FA_STATE_DTYPE above. The per-tile
# `tile_state` is still in the kernel dtype, so it still pays that tax today.
#
# WIDE_LANES runs the per-row lanewise work (mask, scale, exp, P sum) 64 fp16
# lanes at a time -- one whole HVX vector -- instead of 32, which fills half a
# register and so costs a full instruction for half the work. Interleaved path
# only, via `_update_and_write_p_wide`; the row path has no crouton pair to
# build a 64-channel row from.
comptime FA_SM_FOLD_ROW_MAX: Bool = True
comptime FA_SM_WIDE_LANES: Bool = True


@fieldwise_init
struct FAOnlineSoftmax[
    dtype: DType,
    BM: Int,
    BN: Int,
    num_softmax_threads: Int = 2,
    local_window: Int = 0,
    lazy_rescale_threshold: Float32 = 0.0,
    causal: Bool = True,
](Copyable, Movable):
    """Per-K-tile online softmax for FlashAttention.

    Reads S in crouton from VTCM, writes P (unnormalized) in crouton to VTCM,
    updates per-row running (m, l) state across the outer K-loop.

    `lazy_rescale_threshold` (natural-log units): when > 0, a row whose tile
    max grew by less than the threshold this iteration holds the old running
    max and skips the corr exp. Intermediates over-scale by up to
    exp(threshold); the factor cancels in the final O/l.
    """

    @inline(.always)
    def update_and_write_p[
        instrumented: Bool = False,
        interleaved: Bool = False,
        head_parallel: Bool = False,
        fold_row_max: Bool = FA_SM_FOLD_ROW_MAX,
        wide_lanes: Bool = FA_SM_WIDE_LANES,
        # Rows sharing one query position. Above 1, `q_global_base` is the
        # position times `rows_per_pos` plus the tile's first row, so row `r`
        # sits at `(q_global_base + r) // rows_per_pos` (packed verify rows).
        rows_per_pos: Int = 1,
    ](
        self,
        s_crouton: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        p_crouton: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        running_state: Pointer[
            OnlineState[FA_STATE_DTYPE, 1], MutUnsafeAnyOrigin
        ],
        correction_out: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        thread_id: UInt32,
        scale: Scalar[Self.dtype],
        kv_len: Int,
        kv_tile_start: Int,
        q_global_base: Int,
        q_rows: Int,
        tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin] = Pointer[
            UInt64, MutUnsafeAnyOrigin
        ].unsafe_dangling(),
        kvi: Int = 0,
        head_idx: Int = 0,
    ):
        """Fused causal-mask + two row passes + cross-tile state merge.

        Applies the per-row causal (and, when `Self.local_window > 0`,
        sliding-window) mask to S in HVX registers as it's loaded, fusing
        the mask into the load -- no crouton store-back between mask and
        max-scan.

        `scale` is the attention scale, broadcast on-device into a 32-wide
        vector. Passed inline as a scalar (not a device buffer) so the kernel
        command buffer carries no small-constant buffer descriptor -- a QAIC
        completion-path hazard under async submission.

        Mask parameters (all Int):
          `kv_len`         -- effective K/V length attended over this call
                              (kv_tile_start + kv_rows for the last tile).
          `kv_tile_start`  -- global start column index for this K/V tile
                              (kvi * BN in the outer body).
          `q_global_base`  -- global row index for `row_start` -- the
                              first row this thread processes maps to
                              q_global_base + row_start.
          `q_rows`         -- number of ACTUAL (non-padded) Q rows in this
                              Q-tile. Rows r >= q_rows get keep=0 -> the
                              row-max stays -inf -> the all-masked branch
                              writes P=0 and corr=1.

        When `instrumented=True`, HVX-T0 stamps PCYCLE at each sub-phase
        boundary of the FIRST row it processes, using slots 10..14 of the
        per-kvi ts buffer. Slot 10=entry, 11=after load+mask+scale+max-scan,
        12=after lazy-rescale, 13=after exp+store+sum, 14=exit.

        When `interleaved=True`, S is read and P written a crouton
        spatial-pair (two rows) at a time in the width=64 domain: one load
        feeds both rows and one store emits both rows (no per-row
        read-modify-write), cutting softmax inner-loop VTCM traffic from 6
        to 2 ops per (col_vec, pair). The per-row math is identical to the
        default row path, so P / corr / running-state are bit-exact.
        Default `False` keeps the row-at-a-time path. Requires
        `rows_per_thread` even (each thread owns whole spatial-pairs).

        When `head_parallel=True` (interleaved only), this thread walks the
        head+pair partition instead of its contiguous M-row band: it owns
        spatial-pairs `sp` with `(head_idx + sp) % num_softmax_threads ==
        thread_id` (see `_hp_first_owned_pair`), where `head_idx` is the packed
        Q-context index this call handles. At a full Q-tile that is the same
        per-thread pair count as the M-row band; at low q it spreads each
        head's few real pairs across all threads so softmax is not serialized
        onto thread 0. Per-row math is unchanged, so real (row < q_rows) P /
        corr / running-state are bit-identical to the M-row split; padding rows
        (row >= q_rows) are left uncomputed (don't-care -- never DMA'd out).
        """
        comptime assert Self.BM % 32 == 0, "BM must be multiple of 32"
        comptime assert Self.BN % 32 == 0, "BN must be multiple of 32"
        comptime assert (
            Self.BM % Self.num_softmax_threads == 0
        ), "BM must divide threads"
        comptime rows_per_thread = Self.BM // Self.num_softmax_threads
        comptime num_col_vecs = Self.BN // 32
        comptime hvx_w = 32
        comptime mask_val = min_or_neg_inf[Self.dtype]()

        var row_start = Int(thread_id) * rows_per_thread
        var row_end = row_start + rows_per_thread
        var scale_vec = SIMD[Self.dtype, 32](scale)
        var mask_vec = SIMD[Self.dtype, 32](mask_val)

        comptime if interleaved and wide_lanes:
            self._update_and_write_p_wide[
                instrumented=instrumented,
                head_parallel=head_parallel,
                fold_row_max=fold_row_max,
                rows_per_pos=rows_per_pos,
            ](
                s_crouton,
                p_crouton,
                running_state,
                correction_out,
                thread_id,
                scale,
                kv_len,
                kv_tile_start,
                q_global_base,
                q_rows,
                tile_ts_buf,
                kvi,
                head_idx,
            )
            return

        comptime if interleaved:
            # Pair-mode: process each crouton spatial-pair (base_row,
            # base_row+1) together in the width=64 domain.
            comptime assert (
                rows_per_thread % 2 == 0
            ), "interleaved path needs rows_per_thread even"
            # Pair-loop bounds. Default: this thread's contiguous M-row band,
            # pairs [row_start/2 ..) stride 1. head_parallel: the head+pair
            # partition -- owned pairs are strided by num_softmax_threads and
            # offset by head_idx (see `_hp_first_owned_pair`), so at low q each
            # HVX thread still draws real pairs from a head instead of idling.
            var pair_lo: Int
            var pair_hi: Int
            var pair_step: Int
            comptime if head_parallel:
                pair_lo = 2 * _hp_first_owned_pair(
                    thread_id, head_idx, Self.num_softmax_threads
                )
                pair_hi = Self.BM
                pair_step = 2 * Self.num_softmax_threads
            else:
                pair_lo = row_start
                pair_hi = row_end
                pair_step = 2
            for base_row in range(pair_lo, pair_hi, pair_step):
                # Skip spatial-pairs that are entirely padding. Once
                # base_row >= q_rows both rows of this pair (and every later
                # pair -- base_row only grows) are r >= q_rows padding, whose
                # P / corr / running-state feed only discarded outputs (PV
                # output rows are independent; the epilogue DMAs q_rows rows).
                # At decode q_len << BM this drops the padding-inflated softmax
                # work that otherwise dominates the per-tile HVX floor. Pipe
                # wait/done and qaic_sync live in the `_softmax` caller, outside
                # this loop, so every thread's pipe accounting is unchanged
                # regardless of how many pairs it processes.
                if base_row >= q_rows:
                    break

                # Skip spatial-pairs that are entirely padding. Once
                # base_row >= q_rows both rows of this pair (and every later
                # pair -- base_row only grows) are r >= q_rows padding, whose
                # P / corr / running-state feed only discarded outputs (PV
                # output rows are independent; the epilogue DMAs q_rows rows).
                # At decode q_len << BM this drops the padding-inflated softmax
                # work that otherwise dominates the per-tile HVX floor. Pipe
                # wait/done and qaic_sync live in the `_softmax` caller, outside
                # this loop, so every thread's pipe accounting is unchanged
                # regardless of how many pairs it processes.
                if base_row >= q_rows:
                    break

                # Paired S-load: one width=64 crouton-pair load per col_vec,
                # deinterleaved into even/odd rows.
                # s_pair[cv] = even row, s_pair[num_col_vecs + cv] = odd row.
                var s_pair = Array[SIMD[Self.dtype, 32], 2 * num_col_vecs](
                    fill=SIMD[Self.dtype, 32](0)
                )
                comptime for col_vec in range(num_col_vecs):
                    var s_off = _crouton_pair_offset[Self.BN](base_row, col_vec)
                    var s_row_pair = s_crouton.unsafe_load[
                        width=64, alignment=HVX_VECTOR_SIZE
                    ](s_off)
                    var s_ev, s_od = s_row_pair.deinterleave()
                    s_pair[col_vec] = s_ev
                    s_pair[num_col_vecs + col_vec] = s_od

                # Unnormalized P for both rows staged in registers; the
                # paired store below writes the full interleaved pair once.
                var p_pair = Array[SIMD[Self.dtype, 32], 2 * num_col_vecs](
                    fill=SIMD[Self.dtype, 32](0)
                )

                comptime for parity in range(2):
                    var r = base_row + parity
                    comptime base_idx = parity * num_col_vecs

                    comptime if instrumented:
                        if thread_id == 0 and r == row_start:
                            tile_ts_buf.unsafe_offset(
                                kvi * 16 + 10
                            )[] = read_cycle_counter()

                    # Per-row mask bounds (identical to the row path).
                    var q_global = q_global_base + r
                    comptime if rows_per_pos > 1:
                        q_global = (q_global_base + r) // rows_per_pos
                    var causal_keep: Int
                    comptime if Self.causal:
                        causal_keep = q_global
                    else:
                        causal_keep = kv_len - 1
                    var kv_keep = kv_len - 1
                    var keep_global = causal_keep
                    if kv_keep < keep_global:
                        keep_global = kv_keep
                    var local_keep_excl = keep_global + 1 - kv_tile_start
                    if local_keep_excl < 0:
                        local_keep_excl = 0
                    elif local_keep_excl > Self.BN:
                        local_keep_excl = Self.BN
                    if r >= q_rows:
                        local_keep_excl = 0
                    var local_drop_excl = 0
                    comptime if Self.local_window > 0:
                        var start_global = q_global - Self.local_window + 1
                        if start_global > 0:
                            local_drop_excl = start_global - kv_tile_start
                            if local_drop_excl < 0:
                                local_drop_excl = 0
                            elif local_drop_excl > Self.BN:
                                local_drop_excl = Self.BN

                    # Mask + scale the pre-split row (no reload).
                    var s_vecs = Array[SIMD[Self.dtype, 32], num_col_vecs](
                        fill=SIMD[Self.dtype, 32](0)
                    )
                    comptime for col_vec in range(num_col_vecs):
                        var v_in = s_pair[base_idx + col_vec]
                        var c0 = col_vec * hvx_w
                        var keep_count = local_keep_excl - c0
                        if keep_count < 0:
                            keep_count = 0
                        elif keep_count > hvx_w:
                            keep_count = hvx_w
                        comptime if Self.local_window > 0:
                            var drop_count = local_drop_excl - c0
                            if drop_count < 0:
                                drop_count = 0
                            elif drop_count > hvx_w:
                                drop_count = hvx_w
                            var keep_mask = pred[hvx_w](keep_count) & ~pred[
                                hvx_w
                            ](drop_count)
                            s_vecs[col_vec] = (
                                keep_mask.select(v_in, mask_vec) * scale_vec
                            )
                        else:
                            var keep_mask = pred[hvx_w](keep_count)
                            s_vecs[col_vec] = (
                                keep_mask.select(v_in, mask_vec) * scale_vec
                            )

                    # Pass 1: max-scan only.
                    var tile_max: Scalar[FA_STATE_DTYPE]
                    comptime if fold_row_max:
                        # `mask_val` is the identity of `max`, so a fully
                        # masked row still lands on the sentinel and takes the
                        # all-masked branch below. That also makes the
                        # sliding-window early-return in `_max_scan_vec`
                        # redundant here: it guards a width-1 fold that no
                        # longer exists.
                        var row_max_vec = mask_vec
                        comptime for col_vec in range(num_col_vecs):
                            row_max_vec = max(row_max_vec, s_vecs[col_vec])
                        tile_max = _row_max_sf[Self.dtype](row_max_vec)
                    else:
                        var tile_state = OnlineState[Self.dtype, 1]()
                        comptime for col_vec in range(num_col_vecs):
                            _max_scan_vec[Self.dtype, Self.local_window](
                                tile_state, s_vecs[col_vec]
                            )
                        tile_state.reduce()
                        tile_max = tile_state.max[0].cast[FA_STATE_DTYPE]()

                    comptime if instrumented:
                        if thread_id == 0 and r == row_start:
                            tile_ts_buf.unsafe_offset(
                                kvi * 16 + 11
                            )[] = read_cycle_counter()

                    # All-masked row: p_pair[parity] stays zero, corr=1,
                    # state unchanged (matches the row-path continue).
                    #
                    # A row is all-masked exactly when the mask keeps no
                    # column, i.e. when `[local_drop_excl, local_keep_excl)` is
                    # empty. That integer test is what the folded-max sentinel
                    # test was standing in for, and unlike it, it does not
                    # depend on an fp16 -inf surviving a convert into fp32 as
                    # fp32 -inf, which on this generation it does not: reducing
                    # in fp32 leaves a fully masked row's max unequal to the
                    # fp32 sentinel, the branch does not fire, and
                    # `exp_approx(-inf - -inf)` then poisons the row with NaN.
                    # The mask is the only producer of the sentinel here, so
                    # the two predicates agree on every input this kernel can
                    # see.
                    if local_keep_excl <= local_drop_excl:
                        correction_out.unsafe_offset(r)[] = SIMD[Self.dtype, 1](
                            1
                        )[0]
                        continue

                    var old_state = running_state.unsafe_offset(r)[]

                    var new_max: Scalar[FA_STATE_DTYPE]
                    var corr: Scalar[FA_STATE_DTYPE]
                    comptime if Self.lazy_rescale_threshold > 0.0:
                        var diff = tile_max - old_state.max[0]
                        var thr = Self.lazy_rescale_threshold.cast[
                            FA_STATE_DTYPE
                        ]()
                        if diff <= thr:
                            new_max = old_state.max[0]
                            corr = Scalar[FA_STATE_DTYPE](1)
                        else:
                            new_max = max(old_state.max[0], tile_max)
                            corr = exp_approx(old_state.max[0] - new_max)
                    else:
                        new_max = max(old_state.max[0], tile_max)
                        corr = exp_approx(old_state.max[0] - new_max)

                    correction_out.unsafe_offset(r)[] = corr.cast[Self.dtype]()

                    comptime if instrumented:
                        if thread_id == 0 and r == row_start:
                            tile_ts_buf.unsafe_offset(
                                kvi * 16 + 12
                            )[] = read_cycle_counter()

                    # Pass 2: P = exp(S - new_max), staged in p_pair.
                    var m_vec = SIMD[Self.dtype, 32](new_max.cast[Self.dtype]())
                    var row_p_sum_vec = SIMD[Self.dtype, 32](0)
                    comptime for col_vec in range(num_col_vecs):
                        var p_vec = exp_approx(s_vecs[col_vec] - m_vec)
                        p_pair[base_idx + col_vec] = p_vec
                        row_p_sum_vec += p_vec
                    var row_p_sum: Scalar[FA_STATE_DTYPE]
                    comptime if fold_row_max:
                        row_p_sum = _row_sum_sf[Self.dtype](row_p_sum_vec)
                    else:
                        row_p_sum = SIMD[Self.dtype, 1](
                            reduce_add(row_p_sum_vec)[0]
                        ).cast[FA_STATE_DTYPE]()

                    comptime if instrumented:
                        if thread_id == 0 and r == row_start:
                            tile_ts_buf.unsafe_offset(
                                kvi * 16 + 13
                            )[] = read_cycle_counter()

                    running_state.unsafe_offset(r)[] = OnlineState[
                        FA_STATE_DTYPE, 1
                    ](
                        max=new_max,
                        sum=old_state.sum * corr + row_p_sum,
                    )

                    comptime if instrumented:
                        if thread_id == 0 and r == row_start:
                            tile_ts_buf.unsafe_offset(
                                kvi * 16 + 14
                            )[] = read_cycle_counter()

                # Paired P-store: one width=64 store per col_vec for both
                # rows, no read-modify-write.
                comptime for col_vec in range(num_col_vecs):
                    var p_off = _crouton_pair_offset[Self.BN](base_row, col_vec)
                    p_crouton.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                        p_off,
                        p_pair[col_vec].interleave(
                            p_pair[num_col_vecs + col_vec]
                        ),
                    )
            return

        for r in range(row_start, row_end):
            comptime if instrumented:
                if thread_id == 0 and r == row_start:
                    tile_ts_buf.unsafe_offset(
                        kvi * 16 + 10
                    )[] = read_cycle_counter()

            # Per-row mask bounds. `local_keep_excl` = first column in
            # this tile that gets masked to -inf (causal + kv_len clamp);
            # `local_drop_excl` = first column that is NOT below the
            # sliding-window lower bound. Padded rows (r >= q_rows) get
            # keep=0 -> whole row masked -> all-masked branch fires.
            var q_global = q_global_base + r
            comptime if rows_per_pos > 1:
                q_global = (q_global_base + r) // rows_per_pos
            var causal_keep: Int
            comptime if Self.causal:
                causal_keep = q_global
            else:
                causal_keep = kv_len - 1
            var kv_keep = kv_len - 1
            var keep_global = causal_keep
            if kv_keep < keep_global:
                keep_global = kv_keep
            var local_keep_excl = keep_global + 1 - kv_tile_start
            if local_keep_excl < 0:
                local_keep_excl = 0
            elif local_keep_excl > Self.BN:
                local_keep_excl = Self.BN
            if r >= q_rows:
                local_keep_excl = 0
            var local_drop_excl = 0
            comptime if Self.local_window > 0:
                var start_global = q_global - Self.local_window + 1
                if start_global > 0:
                    local_drop_excl = start_global - kv_tile_start
                    if local_drop_excl < 0:
                        local_drop_excl = 0
                    elif local_drop_excl > Self.BN:
                        local_drop_excl = Self.BN

            # Load + mask + scale S once per row, held across pass 1
            # (max-scan) and pass 2 (exp + write): masking fuses into the
            # load -- no crouton store-back between mask and softmax.
            var s_vecs = Array[SIMD[Self.dtype, 32], num_col_vecs](
                fill=SIMD[Self.dtype, 32](0)
            )
            comptime for col_vec in range(num_col_vecs):
                var v_in = load_crouton_row_vec[Self.dtype, Self.BM, Self.BN](
                    s_crouton, r, col_vec
                )
                var c0 = col_vec * hvx_w
                var keep_count = local_keep_excl - c0
                if keep_count < 0:
                    keep_count = 0
                elif keep_count > hvx_w:
                    keep_count = hvx_w
                comptime if Self.local_window > 0:
                    var drop_count = local_drop_excl - c0
                    if drop_count < 0:
                        drop_count = 0
                    elif drop_count > hvx_w:
                        drop_count = hvx_w
                    var keep_mask = pred[hvx_w](keep_count) & ~pred[hvx_w](
                        drop_count
                    )
                    s_vecs[col_vec] = (
                        keep_mask.select(v_in, mask_vec) * scale_vec
                    )
                else:
                    var keep_mask = pred[hvx_w](keep_count)
                    s_vecs[col_vec] = (
                        keep_mask.select(v_in, mask_vec) * scale_vec
                    )
            # Pass 1: max-scan only. tile_state.sum stays at 0 — pass 2
            # recomputes row_p_sum directly against the merged new_max.
            var tile_max: Scalar[FA_STATE_DTYPE]
            comptime if fold_row_max:
                var row_max_vec = mask_vec
                comptime for col_vec in range(num_col_vecs):
                    row_max_vec = max(row_max_vec, s_vecs[col_vec])
                tile_max = _row_max_sf[Self.dtype](row_max_vec)
            else:
                var tile_state = OnlineState[Self.dtype, 1]()
                comptime for col_vec in range(num_col_vecs):
                    _max_scan_vec[Self.dtype, Self.local_window](
                        tile_state, s_vecs[col_vec]
                    )
                tile_state.reduce()
                tile_max = tile_state.max[0].cast[FA_STATE_DTYPE]()

            comptime if instrumented:
                if thread_id == 0 and r == row_start:
                    tile_ts_buf.unsafe_offset(
                        kvi * 16 + 11
                    )[] = read_cycle_counter()

            # All-masked row: tile_state.max stays at -inf, merging would
            # give NaN via exp(-inf - -inf). Skip — state stays, corr=1, P
            # contributes nothing. Sliding-window hits this when the Q row
            # is past every kept column; partial Q-tiles hit it on padded
            # rows (the in-load mask forces r >= q_rows to -inf).
            if local_keep_excl <= local_drop_excl:
                correction_out.unsafe_offset(r)[] = SIMD[Self.dtype, 1](1)[0]
                var zero_vec = SIMD[Self.dtype, 32](0)
                comptime for col_vec in range(num_col_vecs):
                    store_crouton_row_vec[Self.dtype, Self.BM, Self.BN](
                        p_crouton, r, col_vec, zero_vec
                    )
                continue

            var old_state = running_state.unsafe_offset(r)[]

            # Skip the OnlineState.merge call: its tile-sum result goes
            # unused once pass 2 below computes row_p_sum directly, which
            # lets the compiler DCE pass 1's per-element exp.
            #
            # Lazy gate: if the tile's max didn't grow by more than the
            # threshold, hold the old max and set corr = 1. The l/PV
            # over-scale this carries cancels in the final O/l.
            var new_max: Scalar[FA_STATE_DTYPE]
            var corr: Scalar[FA_STATE_DTYPE]
            comptime if Self.lazy_rescale_threshold > 0.0:
                var diff = tile_max - old_state.max[0]
                var thr = Self.lazy_rescale_threshold.cast[FA_STATE_DTYPE]()
                if diff <= thr:
                    new_max = old_state.max[0]
                    corr = Scalar[FA_STATE_DTYPE](1)
                else:
                    new_max = max(old_state.max[0], tile_max)
                    corr = exp_approx(old_state.max[0] - new_max)
            else:
                new_max = max(old_state.max[0], tile_max)
                corr = exp_approx(old_state.max[0] - new_max)

            correction_out.unsafe_offset(r)[] = corr.cast[Self.dtype]()

            comptime if instrumented:
                if thread_id == 0 and r == row_start:
                    tile_ts_buf.unsafe_offset(
                        kvi * 16 + 12
                    )[] = read_cycle_counter()

            # Pass 2: write P = exp(S - new_max) and accumulate the row sum
            # so we can update l without going through merge. S was already
            # pre-scaled in pass 1 and held in `s_vecs`; no reload here.
            var m_vec = SIMD[Self.dtype, 32](new_max.cast[Self.dtype]())
            var row_p_sum_vec = SIMD[Self.dtype, 32](0)
            comptime for col_vec in range(num_col_vecs):
                var p_vec = exp_approx(s_vecs[col_vec] - m_vec)
                store_crouton_row_vec[Self.dtype, Self.BM, Self.BN](
                    p_crouton, r, col_vec, p_vec
                )
                row_p_sum_vec += p_vec
            var row_p_sum: Scalar[FA_STATE_DTYPE]
            comptime if fold_row_max:
                row_p_sum = _row_sum_sf[Self.dtype](row_p_sum_vec)
            else:
                row_p_sum = SIMD[Self.dtype, 1](
                    reduce_add(row_p_sum_vec)[0]
                ).cast[FA_STATE_DTYPE]()

            comptime if instrumented:
                if thread_id == 0 and r == row_start:
                    tile_ts_buf.unsafe_offset(
                        kvi * 16 + 13
                    )[] = read_cycle_counter()

            # l_new = l_old * corr + sum(p_tile). In the lazy branch corr
            # is 1 and new_max is old_max, so the sum stays referenced to
            # the old max.
            running_state.unsafe_offset(r)[] = OnlineState[FA_STATE_DTYPE, 1](
                max=new_max,
                sum=old_state.sum * corr + row_p_sum,
            )

            comptime if instrumented:
                if thread_id == 0 and r == row_start:
                    tile_ts_buf.unsafe_offset(
                        kvi * 16 + 14
                    )[] = read_cycle_counter()

    @inline(.always)
    def _update_and_write_p_wide[
        instrumented: Bool = False,
        head_parallel: Bool = False,
        fold_row_max: Bool = FA_SM_FOLD_ROW_MAX,
        rows_per_pos: Int = 1,
    ](
        self,
        s_crouton: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        p_crouton: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        running_state: Pointer[
            OnlineState[FA_STATE_DTYPE, 1], MutUnsafeAnyOrigin
        ],
        correction_out: Pointer[Scalar[Self.dtype], MutUnsafeAnyOrigin],
        thread_id: UInt32,
        scale: Scalar[Self.dtype],
        kv_len: Int,
        kv_tile_start: Int,
        q_global_base: Int,
        q_rows: Int,
        tile_ts_buf: Pointer[UInt64, MutUnsafeAnyOrigin],
        kvi: Int,
        head_idx: Int,
    ):
        """`update_and_write_p`'s interleaved path at 64 lanes per instruction.

        Same per-row math, same masks, same reduction association and the same
        crouton traffic as the 32-lane interleaved path -- only the lane width
        of the lanewise work changes, from a half-filled HVX register to a
        whole one, so P / corr / running state are bit-identical. A row's 64
        channels span two channel croutons, so the wide row vectors are
        assembled with one `join` + one `deinterleave` per pair of croutons
        and written back with one `interleave` + two half-extracts.

        Kept as a sibling rather than a width parameter on
        `update_and_write_p`: a `comptime`-conditional SIMD length does not
        fold at parse time, so a shared body cannot mix the crouton's fixed
        64-element pair geometry with a parametric lane width.
        """
        comptime assert Self.BM % 32 == 0, "BM must be multiple of 32"
        comptime assert (
            Self.BN % 64 == 0
        ), "wide_lanes needs BN to be a multiple of 64"
        comptime assert (
            Self.BM % Self.num_softmax_threads == 0
        ), "BM must divide threads"
        comptime rows_per_thread = Self.BM // Self.num_softmax_threads
        comptime assert (
            rows_per_thread % 2 == 0
        ), "interleaved path needs rows_per_thread even"
        comptime ncv = Self.BN // 64
        comptime wide_w = 64
        comptime mask_val = min_or_neg_inf[Self.dtype]()

        var row_start = Int(thread_id) * rows_per_thread
        var row_end = row_start + rows_per_thread
        var scale_vec = SIMD[Self.dtype, 64](scale)
        var mask_vec = SIMD[Self.dtype, 64](mask_val)

        # Pair-mode: process each crouton spatial-pair (base_row,
        # base_row+1) together in the width=64 domain.
        # Pair-loop bounds -- identical to the 32-lane path.
        var pair_lo: Int
        var pair_hi: Int
        var pair_step: Int
        comptime if head_parallel:
            pair_lo = 2 * _hp_first_owned_pair(
                thread_id, head_idx, Self.num_softmax_threads
            )
            pair_hi = Self.BM
            pair_step = 2 * Self.num_softmax_threads
        else:
            pair_lo = row_start
            pair_hi = row_end
            pair_step = 2
        for base_row in range(pair_lo, pair_hi, pair_step):
            # Entirely-padding spatial-pairs: see the 32-lane path.
            if base_row >= q_rows:
                break

            # Paired S-load. Channel croutons 2*cv and 2*cv+1 hold
            # channels [64*cv, 64*cv+32) and [64*cv+32, 64*cv+64) of BOTH
            # rows of this spatial pair, each as 32 channels x 2 spatials
            # interleaved. Concatenating the two 64-element pairs gives
            # 128 lanes whose even positions are spatial 0 in channel
            # order and whose odd positions are spatial 1, so ONE
            # deinterleave yields both rows' 64 channels in plain column
            # order -- no per-half fixup, and the concat of two full HVX
            # registers is a register-pair naming, not a shuffle.
            var s_pair = Array[SIMD[Self.dtype, 64], 2 * ncv](
                fill=SIMD[Self.dtype, 64](0)
            )
            comptime for col_vec in range(ncv):
                var s_off_lo = _crouton_pair_offset[Self.BN](
                    base_row, 2 * col_vec
                )
                var s_off_hi = _crouton_pair_offset[Self.BN](
                    base_row, 2 * col_vec + 1
                )
                var s_lo = s_crouton.unsafe_load[
                    width=64, alignment=HVX_VECTOR_SIZE
                ](s_off_lo)
                var s_hi = s_crouton.unsafe_load[
                    width=64, alignment=HVX_VECTOR_SIZE
                ](s_off_hi)
                var s_ev, s_od = s_lo.join(s_hi).deinterleave()
                s_pair[col_vec] = s_ev
                s_pair[ncv + col_vec] = s_od

            # Unnormalized P for both rows staged in registers; the
            # paired store below writes the full interleaved pair once.
            var p_pair = Array[SIMD[Self.dtype, 64], 2 * ncv](
                fill=SIMD[Self.dtype, 64](0)
            )

            comptime for parity in range(2):
                var r = base_row + parity
                comptime base_idx = parity * ncv

                comptime if instrumented:
                    if thread_id == 0 and r == row_start:
                        tile_ts_buf.unsafe_offset(
                            kvi * 16 + 10
                        )[] = read_cycle_counter()

                # Per-row mask bounds (identical to the row path).
                var q_global = q_global_base + r
                comptime if rows_per_pos > 1:
                    q_global = (q_global_base + r) // rows_per_pos
                var causal_keep: Int
                comptime if Self.causal:
                    causal_keep = q_global
                else:
                    causal_keep = kv_len - 1
                var kv_keep = kv_len - 1
                var keep_global = causal_keep
                if kv_keep < keep_global:
                    keep_global = kv_keep
                var local_keep_excl = keep_global + 1 - kv_tile_start
                if local_keep_excl < 0:
                    local_keep_excl = 0
                elif local_keep_excl > Self.BN:
                    local_keep_excl = Self.BN
                if r >= q_rows:
                    local_keep_excl = 0
                var local_drop_excl = 0
                comptime if Self.local_window > 0:
                    var start_global = q_global - Self.local_window + 1
                    if start_global > 0:
                        local_drop_excl = start_global - kv_tile_start
                        if local_drop_excl < 0:
                            local_drop_excl = 0
                        elif local_drop_excl > Self.BN:
                            local_drop_excl = Self.BN

                # Mask + scale the pre-split row (no reload). A full tile
                # with no window needs no mask: the select is all-true, but
                # the compiler cannot know `keep_count == 64` at runtime.
                var s_vecs = Array[SIMD[Self.dtype, 64], ncv](
                    fill=SIMD[Self.dtype, 64](0)
                )
                comptime if Self.local_window == 0:
                    if local_keep_excl >= Self.BN:
                        comptime for col_vec in range(ncv):
                            s_vecs[col_vec] = (
                                s_pair[base_idx + col_vec] * scale_vec
                            )
                    else:
                        comptime for col_vec in range(ncv):
                            var v_in = s_pair[base_idx + col_vec]
                            var c0 = col_vec * wide_w
                            var keep_count = local_keep_excl - c0
                            if keep_count < 0:
                                keep_count = 0
                            elif keep_count > wide_w:
                                keep_count = wide_w
                            var keep_mask = pred[wide_w](keep_count)
                            s_vecs[col_vec] = (
                                keep_mask.select(v_in, mask_vec) * scale_vec
                            )
                else:
                    comptime for col_vec in range(ncv):
                        var v_in = s_pair[base_idx + col_vec]
                        var c0 = col_vec * wide_w
                        var keep_count = local_keep_excl - c0
                        if keep_count < 0:
                            keep_count = 0
                        elif keep_count > wide_w:
                            keep_count = wide_w
                        var drop_count = local_drop_excl - c0
                        if drop_count < 0:
                            drop_count = 0
                        elif drop_count > wide_w:
                            drop_count = wide_w
                        var keep_mask = pred[wide_w](keep_count) & ~pred[
                            wide_w
                        ](drop_count)
                        s_vecs[col_vec] = (
                            keep_mask.select(v_in, mask_vec) * scale_vec
                        )

                # Pass 1: max-scan only. `_max_scan_vec` is 32-lane, so
                # the non-folded arm inlines its body at 64 lanes here;
                # the fold arm is the same shape as the 32-lane path's,
                # after one exact lanewise fold of the two 32-lane halves
                # down to the width `_row_max_sf` takes.
                var tile_max: Scalar[FA_STATE_DTYPE]
                comptime if fold_row_max:
                    var row_max_vec = mask_vec
                    comptime if ncv == 8:
                        # Pairwise tree: depth 3 instead of the linear 7.
                        # fp16 max is exact and associative, so this is
                        # bit-identical to the chain.
                        var m01 = max(s_vecs[0], s_vecs[1])
                        var m23 = max(s_vecs[2], s_vecs[3])
                        var m45 = max(s_vecs[4], s_vecs[5])
                        var m67 = max(s_vecs[6], s_vecs[7])
                        row_max_vec = max(max(m01, m23), max(m45, m67))
                    else:
                        comptime for col_vec in range(ncv):
                            row_max_vec = max(row_max_vec, s_vecs[col_vec])
                    tile_max = _row_max_sf[Self.dtype](
                        max(
                            row_max_vec.slice[32, offset=0](),
                            row_max_vec.slice[32, offset=32](),
                        )
                    )
                else:
                    var tile_state = OnlineState[Self.dtype, 1]()
                    comptime for col_vec in range(ncv):
                        var v_max = SIMD[Self.dtype, 1](
                            reduce_max(s_vecs[col_vec])[0]
                        )
                        comptime if Self.local_window > 0:
                            if v_max[0] != min_or_neg_inf[Self.dtype]():
                                tile_state.max = max(tile_state.max, v_max)
                        else:
                            tile_state.max = max(tile_state.max, v_max)
                    tile_state.reduce()
                    tile_max = tile_state.max[0].cast[FA_STATE_DTYPE]()

                comptime if instrumented:
                    if thread_id == 0 and r == row_start:
                        tile_ts_buf.unsafe_offset(
                            kvi * 16 + 11
                        )[] = read_cycle_counter()

                # All-masked row: see the 32-lane path's note on why this is
                # an integer test on the mask bounds and not a sentinel test
                # on the folded max.
                if local_keep_excl <= local_drop_excl:
                    correction_out.unsafe_offset(r)[] = SIMD[Self.dtype, 1](1)[
                        0
                    ]
                    continue

                var old_state = running_state.unsafe_offset(r)[]

                var new_max: Scalar[FA_STATE_DTYPE]
                var corr: Scalar[FA_STATE_DTYPE]
                comptime if Self.lazy_rescale_threshold > 0.0:
                    var diff = tile_max - old_state.max[0]
                    var thr = Self.lazy_rescale_threshold.cast[FA_STATE_DTYPE]()
                    if diff <= thr:
                        new_max = old_state.max[0]
                        corr = Scalar[FA_STATE_DTYPE](1)
                    else:
                        new_max = max(old_state.max[0], tile_max)
                        corr = exp_approx(old_state.max[0] - new_max)
                else:
                    new_max = max(old_state.max[0], tile_max)
                    corr = exp_approx(old_state.max[0] - new_max)

                correction_out.unsafe_offset(r)[] = corr.cast[Self.dtype]()

                comptime if instrumented:
                    if thread_id == 0 and r == row_start:
                        tile_ts_buf.unsafe_offset(
                            kvi * 16 + 12
                        )[] = read_cycle_counter()

                # Pass 2: P = exp(S - new_max), staged in p_pair.
                var m_vec = SIMD[Self.dtype, 64](new_max.cast[Self.dtype]())
                var row_p_sum_vec = SIMD[Self.dtype, 64](0)
                comptime for col_vec in range(ncv):
                    var p_vec = exp_approx(s_vecs[col_vec] - m_vec)
                    p_pair[base_idx + col_vec] = p_vec
                    comptime if ncv != 8:
                        row_p_sum_vec += p_vec
                comptime if ncv == 8:
                    # Pairwise tree over p_pair; reassociation makes l
                    # tolerance-gated rather than bit-identical.
                    var p01 = p_pair[base_idx + 0] + p_pair[base_idx + 1]
                    var p23 = p_pair[base_idx + 2] + p_pair[base_idx + 3]
                    var p45 = p_pair[base_idx + 4] + p_pair[base_idx + 5]
                    var p67 = p_pair[base_idx + 6] + p_pair[base_idx + 7]
                    row_p_sum_vec = (p01 + p23) + (p45 + p67)
                var row_p_sum: Scalar[FA_STATE_DTYPE]
                comptime if fold_row_max:
                    row_p_sum = _row_sum_sf[Self.dtype](
                        row_p_sum_vec.slice[32, offset=0]()
                        + row_p_sum_vec.slice[32, offset=32]()
                    )
                else:
                    row_p_sum = SIMD[Self.dtype, 1](
                        reduce_add(row_p_sum_vec)[0]
                    ).cast[FA_STATE_DTYPE]()

                comptime if instrumented:
                    if thread_id == 0 and r == row_start:
                        tile_ts_buf.unsafe_offset(
                            kvi * 16 + 13
                        )[] = read_cycle_counter()

                running_state.unsafe_offset(r)[] = OnlineState[
                    FA_STATE_DTYPE, 1
                ](
                    max=new_max,
                    sum=old_state.sum * corr + row_p_sum,
                )

                comptime if instrumented:
                    if thread_id == 0 and r == row_start:
                        tile_ts_buf.unsafe_offset(
                            kvi * 16 + 14
                        )[] = read_cycle_counter()

            # Paired P-store: exact inverse of the wide load.
            # Interleaving the two rows' 64 channels reproduces the two
            # croutons' 64-element pairs back-to-back, so the halves store
            # straight out with no read-modify-write.
            comptime for col_vec in range(ncv):
                var p_wide = p_pair[col_vec].interleave(p_pair[ncv + col_vec])
                var p_off_lo = _crouton_pair_offset[Self.BN](
                    base_row, 2 * col_vec
                )
                var p_off_hi = _crouton_pair_offset[Self.BN](
                    base_row, 2 * col_vec + 1
                )
                p_crouton.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                    p_off_lo, p_wide.slice[64, offset=0]()
                )
                p_crouton.unsafe_store[width=64, alignment=HVX_VECTOR_SIZE](
                    p_off_hi, p_wide.slice[64, offset=64]()
                )
        return
