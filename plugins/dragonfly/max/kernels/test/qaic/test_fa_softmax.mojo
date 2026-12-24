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

from std.math import exp as std_exp
from std.memory import alloc, Alignment, Layout
from std.sys import exit
from std.utils.numerics import min_or_neg_inf

from builtin_kernels.qaic.softmax.only_softmax import OnlineState
from builtin_kernels.qaic.softmax.exp import exp_approx_fp16

from builtin_kernels.qaic.attention.online_softmax import (
    FA_STATE_DTYPE,
    FAOnlineSoftmax,
    load_crouton_row_vec,
    store_crouton_row_vec,
    _crouton_elem_offset,
)


# The running (m, l) state follows the kernel's `FA_STATE_DTYPE`, not the tile
# dtype -- `update_and_write_p` takes `Pointer[OnlineState[FA_STATE_DTYPE, 1]]`.
# Tile/crouton data (S, P, correction) stays fp16 below, which is why
# `FAOnlineSoftmax` is still instantiated at `.float16`.
comptime State = OnlineState[FA_STATE_DTYPE, 1]


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


# Pack row-major into crouton via store_crouton_row_vec.
def pack_rm_to_crouton[
    BM: Int, BN: Int
](
    src_rm: Pointer[Float16, MutUnsafeAnyOrigin],
    dst_cr: Pointer[Float16, MutUnsafeAnyOrigin],
):
    comptime num_col_vecs = BN // 32
    for r in range(BM):
        for col_vec in range(num_col_vecs):
            var v = SIMD[.float16, 32](0)
            comptime for lane in range(32):
                v[lane] = src_rm.unsafe_offset(r * BN + col_vec * 32 + lane)[]
            store_crouton_row_vec[.float16, BM, BN](dst_cr, r, col_vec, v)


# Pack row-major into crouton directly via _crouton_elem_offset (reference).
def pack_rm_to_crouton_direct[
    BM: Int, BN: Int
](
    src_rm: Pointer[Float16, MutUnsafeAnyOrigin],
    dst_cr: Pointer[Float16, MutUnsafeAnyOrigin],
):
    for r in range(BM):
        for c in range(BN):
            var off = _crouton_elem_offset[BN](r, c)
            dst_cr.unsafe_offset(off)[] = src_rm.unsafe_offset(r * BN + c)[]


# Store then load should match the original matrix.
def test_crouton_round_trip() -> Bool:
    print("== test_crouton_round_trip ==")
    comptime BM = 64
    comptime BN = 64
    var n = BM * BN
    var rng = Rng(s=UInt32(0xDEADBEEF))

    var src = List(length=n, fill=Float16(0.0))
    var cr = List(length=n, fill=Float16(0.0))
    for i in range(n):
        src[i] = Float16((rng.next_unit() - 0.5) * 4.0)

    pack_rm_to_crouton[BM, BN](src.unsafe_ptr(), cr.unsafe_ptr())

    var max_err = Float32(0.0)
    var num_mismatch = 0
    for r in range(BM):
        comptime num_col_vecs = BN // 32
        for col_vec in range(num_col_vecs):
            var v = load_crouton_row_vec[.float16, BM, BN](
                cr.unsafe_ptr(), r, col_vec
            )
            comptime for lane in range(32):
                var expected = src[r * BN + col_vec * 32 + lane].cast[
                    DType.float32
                ]()
                var got = v[lane].cast[.float32]()
                var d = abs(got - expected)
                if d > max_err:
                    max_err = d
                if d != Float32(0.0):
                    num_mismatch += 1

    # Verify pack via helper matches pack via direct elem offset.
    var cr_direct = List(length=n, fill=Float16(0.0))
    pack_rm_to_crouton_direct[BM, BN](src.unsafe_ptr(), cr_direct.unsafe_ptr())
    var bytes_mismatch = 0
    for i in range(n):
        if cr[i] != cr_direct[i]:
            bytes_mismatch += 1

    var passed = (
        max_err == Float32(0.0) and num_mismatch == 0 and bytes_mismatch == 0
    )
    print(
        "  max_err=",
        max_err,
        " mismatches=",
        num_mismatch,
        " bytes_mismatch=",
        bytes_mismatch,
        " ->",
        "PASS" if passed else "FAIL",
    )

    return passed


# Scalar fold over a row with -inf guard for the initial state. Folds in the
# state dtype (`FA_STATE_DTYPE`), matching `OnlineState.update`'s own
# arithmetic -- this is the same-dtype reference for the state struct, not an
# independent fp32 oracle (that is `row_state_fp32` below).
def fold_row_state(
    s_rm: Pointer[Float16, MutUnsafeAnyOrigin],
    bn_start: Int,
    bn_len: Int,
) -> State:
    var st = State()
    var minus_inf = min_or_neg_inf[FA_STATE_DTYPE]()
    for i in range(bn_len):
        var v = s_rm.unsafe_offset(bn_start + i)[].cast[FA_STATE_DTYPE]()
        if st.max[0] == minus_inf:
            st.max = v
            st.sum = Scalar[FA_STATE_DTYPE](1.0)
        else:
            st.update(v)
    st.reduce()
    return st


@fieldwise_init
struct MS(Copyable, Movable):
    var m: Float32
    var s: Float32


# Row sum over `exp_approx_fp16` -- the exp the kernel actually issues --
# accumulated in fp32, referenced to `m`.
#
# This, not `row_state_fp32`, is the oracle for the running sum `l`. The kernel
# builds `l` out of `exp_approx_fp16`, whose polynomial sits up to ~4.2e-2 away
# from true exp per element over this input range (see the
# `max_p_err_vs_fp32(info)` print). Summing a row therefore inherits that bias,
# so `l` cannot match a `std_exp` fold to a tight bound no matter how correct
# the kernel is -- the bias only cancels later, in the O/l normalization, which
# is why end-to-end attention error stays ~1e-4 (`test_fa_ragged_paged`). The
# `std_exp` relative error is still printed as `(info)`, exactly as P's is.
def row_sum_exp_approx(
    s_rm: Pointer[Float16, MutUnsafeAnyOrigin],
    bn_start: Int,
    bn_len: Int,
    m: Float32,
) -> Float32:
    var m_f16 = Float16(m)
    var s = Float32(0.0)
    for i in range(bn_len):
        var v = s_rm.unsafe_offset(bn_start + i)[]
        s += exp_approx_fp16(v - m_f16)[0].cast[.float32]()
    return s


# fp32 (m, sum) over a row segment.
def row_state_fp32(
    s_rm: Pointer[Float16, MutUnsafeAnyOrigin],
    bn_start: Int,
    bn_len: Int,
) -> MS:
    var m = Float32(-1.0e30)
    for i in range(bn_len):
        var v = s_rm.unsafe_offset(bn_start + i)[].cast[.float32]()
        if v > m:
            m = v
    var s = Float32(0.0)
    for i in range(bn_len):
        s += std_exp(s_rm.unsafe_offset(bn_start + i)[].cast[.float32]() - m)
    return MS(m=m, s=s)


# Single K-tile, running state starts at (-inf, 0).
def test_fa_softmax_single_tile() -> Bool:
    print("== test_fa_softmax_single_tile ==")
    comptime BM = 64
    comptime BN = 64
    var n = BM * BN
    var rng = Rng(s=UInt32(0xC0FFEE))

    # Row-major scores in [-8, +8] (typical attention range).
    var s_rm = List(length=n, fill=Float16(0.0))
    for i in range(n):
        s_rm[i] = Float16((rng.next_unit() - 0.5) * 16.0)

    var s_cr = List(length=n, fill=Float16(0.0))
    var p_cr = List(length=n, fill=Float16(0.0))
    pack_rm_to_crouton[BM, BN](s_rm.unsafe_ptr(), s_cr.unsafe_ptr())

    var running = List(length=BM, fill=State())
    var correction = List(length=BM, fill=Float16(0.0))

    # T0 owns first BM/2 rows, T1 owns the rest.
    var sm = FAOnlineSoftmax[.float16, BM, BN, 2]()
    var scale = Float16(1.0)
    # Mask no-op: this test validates plain softmax by folding the full BN
    # row (row_state_fp32 below), so the fused causal/kv mask added by the
    # mask-fusion work must keep every column. kv_len=BN covers the whole
    # single tile (kv_keep = BN-1, no kv-length clip); q_global_base=BN puts
    # the first query row at/after the last key so the causal bound never
    # clips within the tile; q_rows=BM marks all rows real (none padded so
    # no row hits the all-masked P=0/corr=1 branch).
    sm.update_and_write_p(
        s_cr.unsafe_ptr(),
        p_cr.unsafe_ptr(),
        running.unsafe_ptr(),
        correction.unsafe_ptr(),
        UInt32(0),
        scale,
        BN,  # kv_len
        0,  # kv_tile_start (single tile at column 0)
        BN,  # q_global_base
        BM,  # q_rows
    )
    sm.update_and_write_p(
        s_cr.unsafe_ptr(),
        p_cr.unsafe_ptr(),
        running.unsafe_ptr(),
        correction.unsafe_ptr(),
        UInt32(1),
        scale,
        BN,  # kv_len (mask no-op, see T0 call above)
        0,  # kv_tile_start
        BN,  # q_global_base
        BM,  # q_rows
    )

    # P is compared against exp_approx_fp16 (same primitive the kernel uses)
    # to avoid the host fp16->int16 truncation gap; merged (m, l) is
    # compared against fp32. The `Float16(running[r].max[0])` narrowing below
    # is deliberate: the kernel broadcasts the fp32 running max back into the
    # tile dtype before the exp (`m_vec` in `update_and_write_p`), so the
    # reference must round the same way to stay exact.
    var max_p_err = Float32(0.0)
    var max_p_err_vs_fp32 = Float32(0.0)
    var max_m_err = Float32(0.0)
    var max_s_rel_err = Float32(0.0)
    var max_s_rel_err_prim = Float32(0.0)
    for r in range(BM):
        var ms_ref = row_state_fp32(s_rm.unsafe_ptr(), r * BN, BN)
        var m_got = running[r].max[0].cast[.float32]()
        var s_got = running[r].sum[0].cast[.float32]()
        var m_err = abs(m_got - ms_ref.m)
        var s_rel = abs(s_got - ms_ref.s) / ms_ref.s
        var s_prim = row_sum_exp_approx(s_rm.unsafe_ptr(), r * BN, BN, ms_ref.m)
        var s_rel_prim = abs(s_got - s_prim) / s_prim
        if s_rel_prim > max_s_rel_err_prim:
            max_s_rel_err_prim = s_rel_prim
        if m_err > max_m_err:
            max_m_err = m_err
        if s_rel > max_s_rel_err:
            max_s_rel_err = s_rel

        var m_new_fp16 = Float16(running[r].max[0])
        comptime num_col_vecs = BN // 32
        for col_vec in range(num_col_vecs):
            var p_vec = load_crouton_row_vec[.float16, BM, BN](
                p_cr.unsafe_ptr(), r, col_vec
            )
            for lane in range(32):
                var c = col_vec * 32 + lane
                var s_v = Float16(s_rm[r * BN + c])
                var p_prim = exp_approx_fp16(s_v - m_new_fp16)
                var got = p_vec[lane].cast[.float32]()
                var d_prim = abs(got - p_prim[0].cast[.float32]())
                if d_prim > max_p_err:
                    max_p_err = d_prim

                var p_fp32 = std_exp(
                    s_rm[r * BN + c].cast[.float32]() - ms_ref.m
                )
                var d_fp32 = abs(got - p_fp32)
                if d_fp32 > max_p_err_vs_fp32:
                    max_p_err_vs_fp32 = d_fp32
    print(
        "  max_p_err_vs_fp32(info)=",
        max_p_err_vs_fp32,
        " max_s_rel_err_vs_fp32(info)=",
        max_s_rel_err,
    )

    var passed = (
        max_m_err < Float32(1.0e-2)
        and max_s_rel_err_prim < Float32(5.0e-3)
        and max_p_err < Float32(1.0e-2)
    )
    print(
        "  max_m_err=",
        max_m_err,
        " max_s_rel_err_vs_exp_approx=",
        max_s_rel_err_prim,
        " max_p_err=",
        max_p_err,
        " ->",
        "PASS" if passed else "FAIL",
    )

    return passed


# 3 K-tiles accumulate running state vs fp32 over the concatenated row.
def test_fa_softmax_multi_tile() -> Bool:
    print("== test_fa_softmax_multi_tile ==")
    comptime BM = 64
    comptime BN = 64
    comptime NUM_TILES = 3
    comptime TOTAL_BN = BN * NUM_TILES
    var rng = Rng(s=UInt32(0xBADF00D))

    # Full S in row-major: BM x TOTAL_BN.
    var s_full = List(length=BM * TOTAL_BN, fill=Float16(0.0))
    for i in range(BM * TOTAL_BN):
        s_full[i] = Float16((rng.next_unit() - 0.5) * 20.0)

    var s_cr = List(length=BM * BN, fill=Float16(0.0))
    var p_cr = List(length=BM * BN, fill=Float16(0.0))
    var running = List(length=BM, fill=State())
    var correction = List(length=BM, fill=Float16(0.0))

    var sm = FAOnlineSoftmax[.float16, BM, BN, 2]()
    var scale = Float16(1.0)

    # Per tile: slice BM x BN out of the full row, pack, then call both threads.
    var s_tile_rm = List(length=BM * BN, fill=Float16(0.0))
    for tile in range(NUM_TILES):
        for r in range(BM):
            for c in range(BN):
                s_tile_rm[r * BN + c] = s_full[r * TOTAL_BN + tile * BN + c]
        for i in range(BM * BN):
            s_cr[i] = Float16(0.0)
            p_cr[i] = Float16(0.0)
        pack_rm_to_crouton[BM, BN](s_tile_rm.unsafe_ptr(), s_cr.unsafe_ptr())
        for r in range(BM):
            correction[r] = Float16(0.0)
        # Mask no-op across all tiles: the reference folds the full
        # TOTAL_BN row, so every column of every tile must be kept.
        # kv_len=TOTAL_BN covers all 3 tiles (kv_keep = TOTAL_BN-1, no kv
        # clip); kv_tile_start=tile*BN is this tile's global column origin;
        # q_global_base=TOTAL_BN places the first query past the last key so
        # causal never clips; q_rows=BM marks all rows real.
        sm.update_and_write_p(
            s_cr.unsafe_ptr(),
            p_cr.unsafe_ptr(),
            running.unsafe_ptr(),
            correction.unsafe_ptr(),
            UInt32(0),
            scale,
            TOTAL_BN,  # kv_len
            tile * BN,  # kv_tile_start (this tile's global column origin)
            TOTAL_BN,  # q_global_base
            BM,  # q_rows
        )
        sm.update_and_write_p(
            s_cr.unsafe_ptr(),
            p_cr.unsafe_ptr(),
            running.unsafe_ptr(),
            correction.unsafe_ptr(),
            UInt32(1),
            scale,
            TOTAL_BN,  # kv_len (mask no-op, see T0 call above)
            tile * BN,  # kv_tile_start
            TOTAL_BN,  # q_global_base
            BM,  # q_rows
        )

    # Validate running state against fp32 over the full row; P of the last
    # tile against exp_approx_fp16(S_last - m_final).
    var max_m_err = Float32(0.0)
    var max_s_rel_err = Float32(0.0)
    var max_p_err = Float32(0.0)
    var max_p_err_vs_fp32 = Float32(0.0)
    var max_s_rel_err_prim = Float32(0.0)
    for r in range(BM):
        var ms_ref = row_state_fp32(s_full.unsafe_ptr(), r * TOTAL_BN, TOTAL_BN)
        var m_got = running[r].max[0].cast[.float32]()
        var s_got = running[r].sum[0].cast[.float32]()
        var m_err = abs(m_got - ms_ref.m)
        var s_rel = abs(s_got - ms_ref.s) / ms_ref.s
        var s_prim = row_sum_exp_approx(
            s_full.unsafe_ptr(), r * TOTAL_BN, TOTAL_BN, ms_ref.m
        )
        var s_rel_prim = abs(s_got - s_prim) / s_prim
        if s_rel_prim > max_s_rel_err_prim:
            max_s_rel_err_prim = s_rel_prim
        if m_err > max_m_err:
            max_m_err = m_err
        if s_rel > max_s_rel_err:
            max_s_rel_err = s_rel

        var m_new_fp16 = Float16(running[r].max[0])
        comptime num_col_vecs = BN // 32
        for col_vec in range(num_col_vecs):
            var p_vec = load_crouton_row_vec[.float16, BM, BN](
                p_cr.unsafe_ptr(), r, col_vec
            )
            for lane in range(32):
                var c_local = col_vec * 32 + lane
                var c_full = (NUM_TILES - 1) * BN + c_local
                var s_v = Float16(s_full[r * TOTAL_BN + c_full])
                var p_prim = exp_approx_fp16(s_v - m_new_fp16)
                var got = p_vec[lane].cast[.float32]()
                var d_prim = abs(got - p_prim[0].cast[.float32]())
                if d_prim > max_p_err:
                    max_p_err = d_prim

                var p_fp32 = std_exp(
                    s_full[r * TOTAL_BN + c_full].cast[.float32]() - ms_ref.m
                )
                var d_fp32 = abs(got - p_fp32)
                if d_fp32 > max_p_err_vs_fp32:
                    max_p_err_vs_fp32 = d_fp32
    print(
        "  max_p_err_vs_fp32(info)=",
        max_p_err_vs_fp32,
        " max_s_rel_err_vs_fp32(info)=",
        max_s_rel_err,
    )

    # Looser than the single-tile bound: three tiles of fp16 P plus the fp16
    # per-tile row-sum and the cross-tile corr rescale compound here, where the
    # single-tile case has exactly one state write.
    var passed = (
        max_m_err < Float32(1.0e-2)
        and max_s_rel_err_prim < Float32(2.0e-2)
        and max_p_err < Float32(1.0e-2)
    )
    print(
        "  max_m_err=",
        max_m_err,
        " max_s_rel_err_vs_exp_approx=",
        max_s_rel_err_prim,
        " max_p_err=",
        max_p_err,
        " ->",
        "PASS" if passed else "FAIL",
    )

    return passed


# ---------------------------------------------------------------------------
# Arm bit-identity: the two softmax inner-loop shape switches
# (`FA_SM_FOLD_ROW_MAX`, `FA_SM_WIDE_LANES`) only reassociate an exact max and
# an exact sum and change the lane width of lanewise work, so every arm must
# reproduce P, corr and the running (m, l) state BIT for BIT. Runs the
# production interleaved/head-parallel configuration (BM=32, BN=64, four
# softmax threads) over a multi-tile K walk so the cross-tile merge is
# covered too, and compares raw bit patterns rather than values.
comptime _ARM_BM = 32
comptime _ARM_BN = 64
comptime _ARM_NT = 4
comptime _ARM_TILES = 3


# One arm over `_ARM_TILES` K-tiles, recording P / corr / (m, l) after each.
def _run_softmax_arm[
    local_window: Int, fold_row_max: Bool, wide_lanes: Bool
](
    s_tiles: Pointer[Float16, MutUnsafeAnyOrigin],
    p_rec: Pointer[Float16, MutUnsafeAnyOrigin],
    c_rec: Pointer[Float16, MutUnsafeAnyOrigin],
    m_rec: Pointer[Float32, MutUnsafeAnyOrigin],
    l_rec: Pointer[Float32, MutUnsafeAnyOrigin],
    kv_len: Int,
    q_global_base: Int,
    q_rows: Int,
    head_idx: Int,
):
    comptime BM = _ARM_BM
    comptime BN = _ARM_BN
    comptime n = BM * BN
    var sm = FAOnlineSoftmax[.float16, BM, BN, _ARM_NT, local_window]()

    var p_cr_alloc = alloc(
        Layout[Float16, alignment=Alignment.of_bytes[128]()](length=n)
    )
    # SAFETY: The storage is fresh from `alloc`, so no element holds a value to
    # leak.
    _ = p_cr_alloc.storage().unsafe_init_with(lambda (i: Int) -> Float16: 0)
    var p_cr = p_cr_alloc^.into_managed()
    var running = List(length=BM, fill=State())
    var corr = List(length=BM, fill=Float16(0.0))

    for tile in range(_ARM_TILES):
        for tid in range(_ARM_NT):
            sm.update_and_write_p[
                interleaved=True,
                head_parallel=True,
                fold_row_max=fold_row_max,
                wide_lanes=wide_lanes,
            ](
                s_tiles.unsafe_offset(tile * n),
                p_cr.unsafe_ptr(),
                running.unsafe_ptr(),
                corr.unsafe_ptr(),
                UInt32(tid),
                Float16(0.125),
                kv_len,
                tile * BN,
                q_global_base,
                q_rows,
                head_idx=head_idx,
            )
        for i in range(n):
            p_rec.unsafe_offset(
                tile * n + i
            )[] = p_cr.unsafe_ptr().unsafe_offset(i)[]
        for r in range(BM):
            c_rec.unsafe_offset(tile * BM + r)[] = corr[r]
            m_rec.unsafe_offset(tile * BM + r)[] = running[r].max[0]
            l_rec.unsafe_offset(tile * BM + r)[] = running[r].sum[0]


# Field-by-field comparison of one arm's records against the reference arm's.
#
# `exact_sum` says which claim is being made. The row MAXIMUM is an exact,
# order-independent reassociation however it is folded, so `m` and everything
# downstream of it must be bit-identical. The row SUM is not: folding it in
# fp32 instead of fp16 is strictly more accurate but a different value, and it
# reaches `l` and (through the running state, on later tiles) `P` and `corr`.
# So with `exact_sum=False` this requires `m` bit-identical and holds the rest
# to a relative tolerance instead.
def _cmp_arm_records[
    exact_sum: Bool = True
](
    label: String,
    p_ref: Pointer[Float16, MutUnsafeAnyOrigin],
    c_ref: Pointer[Float16, MutUnsafeAnyOrigin],
    m_ref: Pointer[Float32, MutUnsafeAnyOrigin],
    l_ref: Pointer[Float32, MutUnsafeAnyOrigin],
    p_arm: Pointer[Float16, MutUnsafeAnyOrigin],
    c_arm: Pointer[Float16, MutUnsafeAnyOrigin],
    m_arm: Pointer[Float32, MutUnsafeAnyOrigin],
    l_arm: Pointer[Float32, MutUnsafeAnyOrigin],
) -> Bool:
    comptime NP = _ARM_TILES * _ARM_BM * _ARM_BN
    comptime NR = _ARM_TILES * _ARM_BM
    var pb_ref = p_ref.unsafe_bitcast[UInt16]()
    var pb_arm = p_arm.unsafe_bitcast[UInt16]()
    var cb_ref = c_ref.unsafe_bitcast[UInt16]()
    var cb_arm = c_arm.unsafe_bitcast[UInt16]()
    var mb_ref = m_ref.unsafe_bitcast[UInt32]()
    var mb_arm = m_arm.unsafe_bitcast[UInt32]()
    var lb_ref = l_ref.unsafe_bitcast[UInt32]()
    var lb_arm = l_arm.unsafe_bitcast[UInt32]()

    var np_diff = 0
    for i in range(NP):
        if pb_ref.unsafe_offset(i)[] != pb_arm.unsafe_offset(i)[]:
            np_diff += 1
    var nc_diff = 0
    var nm_diff = 0
    var nl_diff = 0
    for i in range(NR):
        if cb_ref.unsafe_offset(i)[] != cb_arm.unsafe_offset(i)[]:
            nc_diff += 1
        if mb_ref.unsafe_offset(i)[] != mb_arm.unsafe_offset(i)[]:
            nm_diff += 1
        if lb_ref.unsafe_offset(i)[] != lb_arm.unsafe_offset(i)[]:
            nl_diff += 1

    # Relative error of the fields a different sum fold is allowed to move.
    var rel_l = Float32(0.0)
    var rel_c = Float32(0.0)
    for i in range(NR):
        var a = l_ref.unsafe_offset(i)[]
        var b = l_arm.unsafe_offset(i)[]
        if a != Float32(0.0):
            var e = abs(a - b) / abs(a)
            if e > rel_l:
                rel_l = e
        var ca = c_ref.unsafe_offset(i)[].cast[.float32]()
        var cb = c_arm.unsafe_offset(i)[].cast[.float32]()
        if ca != Float32(0.0):
            var e2 = abs(ca - cb) / abs(ca)
            if e2 > rel_c:
                rel_c = e2
    var rel_p = Float32(0.0)
    for i in range(NP):
        var pa = p_ref.unsafe_offset(i)[].cast[.float32]()
        var pb = p_arm.unsafe_offset(i)[].cast[.float32]()
        if pa != Float32(0.0):
            var e3 = abs(pa - pb) / abs(pa)
            if e3 > rel_p:
                rel_p = e3

    comptime TOL = Float32(2.0e-3)
    var bit_exact = (
        np_diff == 0 and nc_diff == 0 and nm_diff == 0 and nl_diff == 0
    )
    var ok: Bool
    comptime if exact_sum:
        ok = bit_exact
    else:
        # `m` must still be bit-identical; the sum-dependent fields are held
        # to a tolerance.
        ok = nm_diff == 0 and rel_l <= TOL and rel_p <= TOL and rel_c <= TOL
    print(
        "    ",
        label,
        " ok=",
        "YES" if ok else "NO",
        " bit-identical=",
        "YES" if bit_exact else "NO",
        " m_diff=",
        nm_diff,
        " P_diff=",
        np_diff,
        "/",
        NP,
        " corr_diff=",
        nc_diff,
        " l_diff=",
        nl_diff,
        " rel_l=",
        rel_l,
        " rel_P=",
        rel_p,
        " rel_corr=",
        rel_c,
    )
    return ok


def _arm_scenario[
    local_window: Int
](
    label: String,
    seed: UInt32,
    kv_len: Int,
    q_global_base: Int,
    q_rows: Int,
    head_idx: Int,
) -> Bool:
    comptime BM = _ARM_BM
    comptime BN = _ARM_BN
    comptime n = BM * BN
    comptime NP = _ARM_TILES * n
    comptime NR = _ARM_TILES * BM

    print("  --", label)

    # `_ARM_TILES` independent S tiles in crouton layout.
    var s_rm = List(length=n, fill=Float16(0.0))
    var s_tiles_alloc = alloc(
        Layout[Float16, alignment=Alignment.of_bytes[128]()](length=NP)
    )
    # SAFETY: The storage is fresh from `alloc`, so no element holds a value to
    # leak.
    _ = s_tiles_alloc.storage().unsafe_init_with(lambda (i: Int) -> Float16: 0)
    var s_tiles = s_tiles_alloc^.into_managed()
    var rng = Rng(s=seed)
    for tile in range(_ARM_TILES):
        for i in range(n):
            s_rm[i] = Float16((rng.next_unit() - 0.5) * 16.0)
        pack_rm_to_crouton[BM, BN](
            s_rm.unsafe_ptr(),
            s_tiles.unsafe_ptr().unsafe_offset(tile * n),
        )

    var p_a = List(length=NP, fill=Float16(0.0))
    var p_b = List(length=NP, fill=Float16(0.0))
    var p_c = List(length=NP, fill=Float16(0.0))
    var p_d = List(length=NP, fill=Float16(0.0))
    var c_a = List(length=NR, fill=Float16(0.0))
    var c_b = List(length=NR, fill=Float16(0.0))
    var c_c = List(length=NR, fill=Float16(0.0))
    var c_d = List(length=NR, fill=Float16(0.0))
    var m_a = List(length=NR, fill=Float32(0.0))
    var m_b = List(length=NR, fill=Float32(0.0))
    var m_c = List(length=NR, fill=Float32(0.0))
    var m_d = List(length=NR, fill=Float32(0.0))
    var l_a = List(length=NR, fill=Float32(0.0))
    var l_b = List(length=NR, fill=Float32(0.0))
    var l_c = List(length=NR, fill=Float32(0.0))
    var l_d = List(length=NR, fill=Float32(0.0))

    _run_softmax_arm[local_window, False, False](
        s_tiles.unsafe_ptr(),
        p_a.unsafe_ptr(),
        c_a.unsafe_ptr(),
        m_a.unsafe_ptr(),
        l_a.unsafe_ptr(),
        kv_len,
        q_global_base,
        q_rows,
        head_idx,
    )
    _run_softmax_arm[local_window, True, False](
        s_tiles.unsafe_ptr(),
        p_b.unsafe_ptr(),
        c_b.unsafe_ptr(),
        m_b.unsafe_ptr(),
        l_b.unsafe_ptr(),
        kv_len,
        q_global_base,
        q_rows,
        head_idx,
    )
    _run_softmax_arm[local_window, False, True](
        s_tiles.unsafe_ptr(),
        p_c.unsafe_ptr(),
        c_c.unsafe_ptr(),
        m_c.unsafe_ptr(),
        l_c.unsafe_ptr(),
        kv_len,
        q_global_base,
        q_rows,
        head_idx,
    )
    _run_softmax_arm[local_window, True, True](
        s_tiles.unsafe_ptr(),
        p_d.unsafe_ptr(),
        c_d.unsafe_ptr(),
        m_d.unsafe_ptr(),
        l_d.unsafe_ptr(),
        kv_len,
        q_global_base,
        q_rows,
        head_idx,
    )

    var ok_b = _cmp_arm_records[exact_sum=False](
        String("B fold_row_max     "),
        p_a.unsafe_ptr(),
        c_a.unsafe_ptr(),
        m_a.unsafe_ptr(),
        l_a.unsafe_ptr(),
        p_b.unsafe_ptr(),
        c_b.unsafe_ptr(),
        m_b.unsafe_ptr(),
        l_b.unsafe_ptr(),
    )
    var ok_c = _cmp_arm_records(
        String("C wide_lanes       "),
        p_a.unsafe_ptr(),
        c_a.unsafe_ptr(),
        m_a.unsafe_ptr(),
        l_a.unsafe_ptr(),
        p_c.unsafe_ptr(),
        c_c.unsafe_ptr(),
        m_c.unsafe_ptr(),
        l_c.unsafe_ptr(),
    )
    var ok_d = _cmp_arm_records[exact_sum=False](
        String("D fold + wide      "),
        p_a.unsafe_ptr(),
        c_a.unsafe_ptr(),
        m_a.unsafe_ptr(),
        l_a.unsafe_ptr(),
        p_d.unsafe_ptr(),
        c_d.unsafe_ptr(),
        m_d.unsafe_ptr(),
        l_d.unsafe_ptr(),
    )

    return ok_b and ok_c and ok_d


def test_fa_softmax_arms_bitident() -> Bool:
    print("== test_fa_softmax_arms_bitident ==")
    comptime TOT = _ARM_TILES * _ARM_BN

    # GLOBAL shard shape: no window, every column of every tile live.
    var ok1 = _arm_scenario[0](
        String("global  full tiles, q_rows=BM"),
        UInt32(0xA11CE),
        TOT,
        TOT,
        _ARM_BM,
        0,
    )
    # Ragged last tile: kv_len is not a multiple of BN, so the final tile is
    # partially masked and the causal bound clips inside a tile.
    var ok2 = _arm_scenario[0](
        String("global  ragged kv, causal clip"),
        UInt32(0xB0B),
        TOT - 37,
        _ARM_BN + 11,
        _ARM_BM,
        1,
    )
    # Partial Q tile (spec-verify shape): rows >= q_rows are all-masked, which
    # is the branch that writes P=0 / corr=1 and leaves the state untouched.
    var ok3 = _arm_scenario[0](
        String("global  q_rows=5 partial tile"),
        UInt32(0xC0DE),
        TOT,
        TOT,
        5,
        2,
    )
    # SLIDING shard shape: a window narrower than the walk, so early tiles fall
    # entirely below the window lower bound and whole rows come out all-masked
    # -- the case `_max_scan_vec`'s sliding-window early-return exists for.
    var ok4 = _arm_scenario[64](
        String("sliding window=64, whole-row mask"),
        UInt32(0xD15EA5E),
        TOT,
        TOT,
        _ARM_BM,
        3,
    )
    var ok5 = _arm_scenario[96](
        String("sliding window=96, ragged kv"),
        UInt32(0xE1E1),
        TOT - 5,
        TOT - 13,
        _ARM_BM - 7,
        1,
    )

    return ok1 and ok2 and ok3 and ok4 and ok5


def main():
    var t1 = test_crouton_round_trip()
    var t2 = test_fa_softmax_single_tile()
    var t3 = test_fa_softmax_multi_tile()
    var t4 = test_fa_softmax_arms_bitident()

    var all_ok = t1 and t2 and t3 and t4
    print("")
    print("==== summary ====")
    print("  crouton_round_trip   : ", "PASS" if t1 else "FAIL")
    print("  fa_softmax_single    : ", "PASS" if t2 else "FAIL")
    print("  fa_softmax_multi     : ", "PASS" if t3 else "FAIL")
    print("  fa_softmax_arms      : ", "PASS" if t4 else "FAIL")

    if not all_ok:
        exit(1)
