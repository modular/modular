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
from std.sys import exit

from std.utils.numerics import min_or_neg_inf

from builtin_kernels.qaic.softmax.only_softmax import OnlineState
from builtin_kernels.qaic.softmax.exp import exp_approx_fp16
from builtin_kernels.qaic.softmax.reduce import reduce_sum_f32x4


# Scalar fp16 OnlineState (width=1) so this runs on the CPU.
#
# fp16 here is deliberate and is NOT the FA running-state dtype: this file
# tests the generic `OnlineState` struct (`update` / `merge` / `reduce`) and
# its fp16 `exp_approx` path against `exp_approx_fp16` below. The FA kernels
# hold their running (m, l) state at `FA_STATE_DTYPE` instead -- see
# `test_fa_softmax.mojo`. Do not "sync" this alias to fp32; that would drop
# the only coverage of the fp16 instantiation.
comptime State = OnlineState[.float16, 1]


# xorshift32 PRNG (self-contained).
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


@fieldwise_init
struct MS(Copyable, Movable):
    var m: Float32
    var s: Float32


# fp32 reference softmax.
def softmax_fp32_ref(
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    n: Int,
    dst: Pointer[Float32, MutUnsafeAnyOrigin],
):
    var m = Float32(-1.0e30)
    for i in range(n):
        var v = x.unsafe_offset(i)[].cast[.float32]()
        if v > m:
            m = v
    var s = Float32(0.0)
    for i in range(n):
        dst.unsafe_offset(i)[] = std_exp(
            x.unsafe_offset(i)[].cast[.float32]() - m
        )
        s += dst.unsafe_offset(i)[]
    var inv = Float32(1.0) / s
    for i in range(n):
        dst.unsafe_offset(i)[] = dst.unsafe_offset(i)[] * inv


# fp32 (m, sum) over a vector.
def state_fp32_ref(x: Pointer[Float16, MutUnsafeAnyOrigin], n: Int) -> MS:
    var m = Float32(-1.0e30)
    for i in range(n):
        var v = x.unsafe_offset(i)[].cast[.float32]()
        if v > m:
            m = v
    var s = Float32(0.0)
    for i in range(n):
        s += std_exp(x.unsafe_offset(i)[].cast[.float32]() - m)
    return MS(m=m, s=s)


# Test-only wrapper around OnlineState.update: detect the -inf initial state
# and seed from the first input. The CPU mirror of exp_approx_fp16 evaluates
# fp16->int16 on -inf, which is UB; HVX `vexp(-inf)` saturates to 0.
def update_guarded(mut st: State, vec: Float16):
    var minus_inf = min_or_neg_inf[.float16]()
    if st.max[0] == minus_inf:
        st.max = vec
        st.sum = Float16(Float16(1.0))
    else:
        st.update(vec)


def fold_state(x: Pointer[Float16, MutUnsafeAnyOrigin], n: Int) -> State:
    var st = State()
    for i in range(n):
        update_guarded(st, Float16(x.unsafe_offset(i)[]))
    st.reduce()
    return st


def test_online_state_update_single_tile() -> Bool:
    print("== test_online_state_update_single_tile ==")
    var n = 32
    var rng = Rng(s=UInt32(0xC0FFEE))
    var x = List(length=n, fill=Float16(0))
    # ~[-8, +8] (typical attention range).
    for i in range(n):
        x[i] = Float16((rng.next_unit() - 0.5) * 16.0)

    var st = fold_state(x.unsafe_ptr(), n)
    var ref_ms = state_fp32_ref(x.unsafe_ptr(), n)

    var p_ref = List(length=n, fill=Float32(0))
    softmax_fp32_ref(x.unsafe_ptr(), n, p_ref.unsafe_ptr())

    var got_m = st.max[0].cast[.float32]()
    var got_s = st.sum[0].cast[.float32]()

    var max_err = Float32(0.0)
    for i in range(n):
        var ex = exp_approx_fp16(Float16(x[i]) - Float16(st.max[0]))
        var p = ex[0].cast[.float32]() / got_s
        var d = abs(p - p_ref[i])
        if d > max_err:
            max_err = d

    var passed = max_err < Float32(1.0e-3)
    print(
        "  m_got=",
        got_m,
        " m_ref=",
        ref_ms.m,
        " s_got=",
        got_s,
        " s_ref=",
        ref_ms.s,
        " max_err=",
        max_err,
        " ->",
        "PASS" if passed else "FAIL",
    )

    return passed


def test_online_state_merge_two_tiles() -> Bool:
    print("== test_online_state_merge_two_tiles ==")
    var n_lhs = 24
    var n_rhs = 40
    var n = n_lhs + n_rhs

    var rng = Rng(s=UInt32(0xBADF00D))
    var x = List(length=n, fill=Float16(0))
    for i in range(n):
        x[i] = Float16((rng.next_unit() - 0.5) * 20.0)

    var st_lhs = fold_state(x.unsafe_ptr(), n_lhs)
    var st_rhs = fold_state(x.unsafe_ptr().unsafe_offset(n_lhs), n_rhs)
    var st_merged = State.merge(st_lhs, st_rhs)

    var st_single = fold_state(x.unsafe_ptr(), n)

    var ref_ms = state_fp32_ref(x.unsafe_ptr(), n)

    var m_merged = st_merged.max[0].cast[.float32]()
    var s_merged = st_merged.sum[0].cast[.float32]()
    var m_single = st_single.max[0].cast[.float32]()
    var s_single = st_single.sum[0].cast[.float32]()

    # Merged (m, l) vs single-pass.
    var m_err = abs(m_merged - m_single)
    var s_rel_err = abs(s_merged - s_single) / s_single

    # Merged probabilities vs fp32 reference.
    var p_ref = List(length=n, fill=Float32(0))
    softmax_fp32_ref(x.unsafe_ptr(), n, p_ref.unsafe_ptr())
    var max_err = Float32(0.0)
    for i in range(n):
        var ex = exp_approx_fp16(Float16(x[i]) - Float16(st_merged.max[0]))
        var p = ex[0].cast[.float32]() / s_merged
        var d = abs(p - p_ref[i])
        if d > max_err:
            max_err = d

    # Primary criterion: merge == single-pass on (m, l). p_max_err captures
    # fp16 accumulation noise at n=64.
    var passed = (
        m_err < Float32(1.0e-3)
        and s_rel_err < Float32(5.0e-3)
        and max_err < Float32(1.0e-2)
    )
    print(
        "  m_merged=",
        m_merged,
        " m_single=",
        m_single,
        " s_merged=",
        s_merged,
        " s_single=",
        s_single,
        " ref=(",
        ref_ms.m,
        ",",
        ref_ms.s,
        ")",
    )
    print(
        "  m_err=",
        m_err,
        " s_rel_err=",
        s_rel_err,
        " p_max_err=",
        max_err,
        " ->",
        "PASS" if passed else "FAIL",
    )

    return passed


def test_edge_cases() -> Bool:
    print("== test_edge_cases ==")
    var n = 16
    var ok = True

    # all-equal: l should be n after subtracting max.
    var x_eq = List(length=n, fill=Float16(2.5))
    var st_eq = fold_state(x_eq.unsafe_ptr(), n)
    var m_eq = st_eq.max[0].cast[.float32]()
    var s_eq = st_eq.sum[0].cast[.float32]()
    var eq_ok = abs(m_eq - Float32(2.5)) < Float32(1.0e-3) and abs(
        s_eq - Float32(n)
    ) < Float32(5.0e-2)
    ok = ok and eq_ok
    print(
        "  all-equal:  m=",
        m_eq,
        " s=",
        s_eq,
        " (expect 2.5,",
        n,
        ") ->",
        "PASS" if eq_ok else "FAIL",
    )

    # large positive (saturation): inputs in [50, 100].
    var x_pos = List(length=n, fill=Float16(0))
    var rng_pos = Rng(s=UInt32(0xAABBCCDD))
    for i in range(n):
        x_pos[i] = Float16(50.0 + rng_pos.next_unit() * 50.0)
    var st_pos = fold_state(x_pos.unsafe_ptr(), n)
    var m_pos = st_pos.max[0].cast[.float32]()
    var s_pos = st_pos.sum[0].cast[.float32]()
    var ref_max = Float32(-1.0e30)
    for i in range(n):
        var v = x_pos[i].cast[.float32]()
        if v > ref_max:
            ref_max = v
    var pos_ok = (
        abs(m_pos - ref_max) < Float32(1.0e-1)
        and s_pos >= Float32(1.0)
        and s_pos < Float32(1.0e6)
    )
    ok = ok and pos_ok
    print(
        "  large-pos:  m=",
        m_pos,
        " s=",
        s_pos,
        " ref_max=",
        ref_max,
        " ->",
        "PASS" if pos_ok else "FAIL",
    )

    # large negative (underflow): inputs in [-100, -50].
    var x_neg = List(length=n, fill=Float16(0))
    var rng_neg = Rng(s=UInt32(0x11223344))
    for i in range(n):
        x_neg[i] = Float16(-100.0 + rng_neg.next_unit() * 50.0)
    var st_neg = fold_state(x_neg.unsafe_ptr(), n)
    var m_neg = st_neg.max[0].cast[.float32]()
    var s_neg = st_neg.sum[0].cast[.float32]()
    var ref_neg_max = Float32(-1.0e30)
    for i in range(n):
        var v = x_neg[i].cast[.float32]()
        if v > ref_neg_max:
            ref_neg_max = v
    var neg_ok = (
        abs(m_neg - ref_neg_max) < Float32(1.0e-1)
        and s_neg >= Float32(1.0)
        and s_neg < Float32(1.0e6)
    )
    ok = ok and neg_ok
    print(
        "  large-neg:  m=",
        m_neg,
        " s=",
        s_neg,
        " ref_max=",
        ref_neg_max,
        " ->",
        "PASS" if neg_ok else "FAIL",
    )

    # monotonicity: ascending x => ascending softmax probs.
    var x_mono = List(
        length=n,
        fill_with=lambda (i: Int) -> Float16: Float16(-4.0 + Float32(i) * 0.5),
    )
    var st_mono = fold_state(x_mono.unsafe_ptr(), n)
    var s_mono = st_mono.sum[0].cast[.float32]()
    var prev_p = Float32(-1.0)
    var mono_ok = True
    for i in range(n):
        var ex = exp_approx_fp16(Float16(x_mono[i]) - Float16(st_mono.max[0]))
        var p = ex[0].cast[.float32]() / s_mono
        if p < prev_p:
            mono_ok = False
        prev_p = p
    ok = ok and mono_ok
    print(
        "  monotonic:  ->",
        "PASS" if mono_ok else "FAIL",
    )

    return ok


def test_reduce_sum_f32x4() -> Bool:
    # Validates the packed 4-way QK reduce used by fa_decode_hvx_ragged_paged:
    # lane 4*m+r must equal reduce_add(a_r) for every group m (replication),
    # which pins down the lane order the decode kernel relies on to splice
    # four adjacent scores per group into the packed score vector.
    print("== test_reduce_sum_f32x4 ==")
    var rng = Rng(s=UInt32(0x5EEDBEE4))
    var a0 = SIMD[.float32, 64](0)
    var a1 = SIMD[.float32, 64](0)
    var a2 = SIMD[.float32, 64](0)
    var a3 = SIMD[.float32, 64](0)
    var s0 = Float32(0.0)
    var s1 = Float32(0.0)
    var s2 = Float32(0.0)
    var s3 = Float32(0.0)
    # Values in ~[-2, 2] (typical fp16 QK partial-product magnitude).
    for i in range(64):
        var v0 = (rng.next_unit() - Float32(0.5)) * Float32(4.0)
        var v1 = (rng.next_unit() - Float32(0.5)) * Float32(4.0)
        var v2 = (rng.next_unit() - Float32(0.5)) * Float32(4.0)
        var v3 = (rng.next_unit() - Float32(0.5)) * Float32(4.0)
        a0[i] = v0
        a1[i] = v1
        a2[i] = v2
        a3[i] = v3
        s0 += v0
        s1 += v1
        s2 += v2
        s3 += v3

    var r = reduce_sum_f32x4(a0, a1, a2, a3)

    var max_err = Float32(0.0)
    var s_ref: Array[Float32, 4] = [s0, s1, s2, s3]
    # Every group of four lanes must hold [s0, s1, s2, s3] (replicated).
    for m in range(8):
        for lane in range(4):
            var e = abs(r[4 * m + lane] - s_ref[lane])
            if e > max_err:
                max_err = e

    var passed = max_err < Float32(1.0e-3)
    print(
        "  s=(",
        s0,
        ",",
        s1,
        ",",
        s2,
        ",",
        s3,
        ") got lane0..3=(",
        r[0],
        ",",
        r[1],
        ",",
        r[2],
        ",",
        r[3],
        ") max_err=",
        max_err,
        " ->",
        "PASS" if passed else "FAIL",
    )
    return passed


def main():
    var t1 = test_online_state_update_single_tile()
    var t2 = test_online_state_merge_two_tiles()
    var t3 = test_edge_cases()
    var t4 = test_reduce_sum_f32x4()

    var all_ok = t1 and t2 and t3 and t4
    print("")
    print("==== summary ====")
    print("  update_single_tile : ", "PASS" if t1 else "FAIL")
    print("  merge_two_tiles    : ", "PASS" if t2 else "FAIL")
    print("  edge_cases         : ", "PASS" if t3 else "FAIL")
    print("  reduce_sum_f32x4   : ", "PASS" if t4 else "FAIL")

    if not all_ok:
        exit(1)
