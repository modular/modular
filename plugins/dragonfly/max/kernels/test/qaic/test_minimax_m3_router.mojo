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
#
# Kernel-level tests for the MiniMax-M3.1 MoE routing prefix the MoE segment
# ops (`moe.minimax_m3_moe_segment_fall` / `_tail`) run, at M3.1's shapes: 128
# experts, top 4, hidden 6144.
#
# - The decode arm: `_router_moe_launch` at one row, which is the one-launch
#   `minimax_m3_router_moe_kernel` (GEMV, route, sort, permute). The same
#   kernel is also launched directly at 2-4 rows: those are the rows the
#   segment megakernel runs the same phases at.
# - The prefill arm: `_router_moe_launch` at 2, 3, 4 and 512 rows, which is
#   the HMX matmul, `minimax_m3_router_prefill_kernel` over its fp16 logits,
#   and the sort-and-permute launch.
#
# Every output is checked against a host reference. Picks must be exact and
# weights within REL_TOL. The decode arm's reference routes the serial f32
# logits; the prefill arm's routes the kernel's own fp16 logits, which are
# checked separately against the serial f32 ones. The sort is checked against
# a host counting sort of the kernel's picks, and the permute against the copy
# rule. Each arm must leave the other arm's logits scratch untouched.
#
# The constructed rows pin `_router_row`'s rules: the tie order, the logit
# floor and the flush behind it, and the dead-lane handling of NaN and inf.
#
# Run on a dragonfly device:
#
#   ./bazelw test --config=local-ai200 --local_test_jobs=1 \
#     --nocache_test_results --curses=no --noshow_progress --test_output=all \
#     //plugins/dragonfly/max/kernels/test/qaic:test_minimax_m3_router.mojo.test
from std.math import abs, exp as std_exp
from std.memory import bitcast
from std.sys import exit
from std.utils.numerics import min_finite, min_or_neg_inf
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.minimax_m3_router import (
    NUM_EXPERTS,
    ROUTED_SCALING_FACTOR,
    TOP_K,
    _LOGIT_FLOOR,
)
from builtin_kernels.qaic.minimax_m3_router_moe import (
    _router_moe_launch,
    minimax_m3_router_moe_kernel,
)
from builtin_kernels.qaic.softmax.exp import exp_approx_fp32
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime HIDDEN: Int = 6144
"""M3.1's hidden size: the gate GEMV's K, and the router input's width."""

comptime REL_TOL: Float32 = 1e-3
"""The routing weights' tolerance against the reference, relative.

`exp_approx_fp32` costs about 1.05e-4 relative in the score, which reaches the
weight twice (the pick's own score and the sum it is divided by), and the fp16
store of the weight up to half an ulp, 4.88e-4. Picks are exact."""

comptime LOGIT_ABS_TOL: Float32 = 5e-5
"""The decode arm's f32 `logits` against the serial f32 reference, absolute.

The two sum in a different order; the measured worst on the random operands is
1.4e-5. An fp16 store of a logit of magnitude 1 rounds by up to 4.9e-4, so this
catches a kernel that rounds the logits it routes on to fp16."""

comptime LOGIT_H_ABS_TOL: Float32 = 0.01
"""The prefill arm's fp16 `logits_h` against the serial f32 reference: this
plus `|logit| * 2^-8`. The HMX matmul accumulates in its own tile order and
precision (observed worst 3.4e-3 at K = 6144); a misrouted or wrong-scale
matmul lands orders of magnitude above it."""

comptime REF_SIGMOID_ZERO: Float32 = -88.72285
"""Below this the reference's f32 sigmoid is exactly 0: `exp(-x)` overflows
f32 just past -88.72284, and `1 / (1 + inf)` is 0. The kernel's logit floor
(-88) and the flush behind it are set against this."""

comptime PREFILL_ROWS: Int = 512
"""A real chunked-prefill width."""


@fieldwise_init
struct Rng(Copyable, Movable):
    """Xorshift32: deterministic cases are worth being able to reproduce on a
    device."""

    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        """A uniform value in [-1, 1) (24 bits of mantissa)."""
        return (
            Float32(Int(self.next_u32() >> UInt32(8))) / Float32(16777216.0)
        ) * 2.0 - 1.0


def _fill_f16(
    mut rng: Rng,
    p: MutPointer[Float16, _],
    n: Int,
    scale: Float32,
    offset: Float32 = 0.0,
):
    """Fills `p` with `offset + scale * u`, u uniform in [-1, 1), rounded to
    the fp16 the kernel's operands arrive in."""
    for i in range(n):
        p.unsafe_offset(i)[] = Float16(offset + rng.next_unit() * scale)


def _fill_f32(
    mut rng: Rng,
    p: MutPointer[Float32, _],
    n: Int,
    scale: Float32,
    offset: Float32 = 0.0,
):
    for i in range(n):
        p.unsafe_offset(i)[] = offset + rng.next_unit() * scale


@inline(.always)
def _f32_bits(x: Float32) -> UInt32:
    return bitcast[.uint32](x)


@inline(.always)
def _is_nan_f32(x: Float32) -> Bool:
    """By the bits, as the kernel tests the raw logit."""
    return (_f32_bits(x) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000)


@inline(.always)
def _f16_bits(x: Float16) -> UInt16:
    return bitcast[.uint16, 1](x)[0]


@inline(.always)
def _f16_is_nan(x: Float16) -> Bool:
    var bits = Int(_f16_bits(x))
    return (bits & 0x7C00) == 0x7C00 and (bits & 0x03FF) != 0


@inline(.always)
def _weight_rel(want: Float16, got: Float16) -> Float32:
    """Relative weight error. Zero is exact (a zero-sum selection must weigh
    exactly 0), and a NaN is an infinite error."""
    if _f16_is_nan(got):
        return Float32(1e30)
    var w = Float32(want)
    var g = Float32(got)
    if w == 0:
        return Float32(0) if g == 0 else Float32(1e30)
    return abs(g - w) / abs(w)


# ===--------------------------------------------------------------------------===
# Host reference
# ===--------------------------------------------------------------------------===


@inline(.always)
def _ref_sigmoid(x: Float32) -> Float32:
    """`1 / (1 + exp(-x))` with the exponential in f64, and the f32 graph's
    exact 0 below `REF_SIGMOID_ZERO` where the f64 form would round to a
    subnormal."""
    if x <= REF_SIGMOID_ZERO:
        return Float32(0)
    return Float32(1.0 / (1.0 + std_exp(-Float64(x))))


def _ref_logits(
    logits: MutPointer[Float32, _],
    rin: ImmPointer[Float16, _],
    gw: ImmPointer[Float16, _],
    num_rows: Int,
):
    """`rin @ gw^T`, accumulated serially in f32 (an fp16 product is exact in
    f32, so only the summation order differs from the kernel's)."""
    for r in range(num_rows):
        for n in range(NUM_EXPERTS):
            var acc = Float32(0)
            for k in range(HIDDEN):
                acc += Float32(rin.unsafe_offset(r * HIDDEN + k)[]) * Float32(
                    gw.unsafe_offset(n * HIDDEN + k)[]
                )
            logits.unsafe_offset(r * NUM_EXPERTS + n)[] = acc


def _ref_route(
    picks: MutPointer[Int32, _],
    weights: MutPointer[Float16, _],
    logits: ImmPointer[Float32, _],
    bias: ImmPointer[Float32, _],
    num_rows: Int,
):
    """Routes `num_rows` rows of f32 logits: sigmoid, bias, top 4 with ties to
    the lower index, weights from the unbiased scores. A lane whose logit is
    NaN, or whose biased score is NaN or -inf, sinks to `min_finite` in the
    scan; one dead through its logit scores 0, one dead through its bias keeps
    its score. Every group is its pick."""
    var scores = List(length=NUM_EXPERTS, fill=Float32(0))
    var scan = List(length=NUM_EXPERTS, fill=Float32(0))
    for r in range(num_rows):
        for n in range(NUM_EXPERTS):
            var logit = logits.unsafe_offset(r * NUM_EXPERTS + n)[]
            var s = Float32(0)
            if not _is_nan_f32(logit):
                s = _ref_sigmoid(logit)
            var b = s + bias.unsafe_offset(n)[]
            var dead = (
                _is_nan_f32(logit)
                or _is_nan_f32(b)
                or _f32_bits(b) == UInt32(0xFF800000)
            )
            scores[n] = s
            scan[n] = min_finite[.float32]() if dead else b
        for ki in range(TOP_K):
            var best = scan[0]
            var best_idx = 0
            for n in range(1, NUM_EXPERTS):
                if scan[n] > best:
                    best = scan[n]
                    best_idx = n
            picks.unsafe_offset(r * TOP_K + ki)[] = Int32(best_idx)
            scan[best_idx] = min_or_neg_inf[.float32]()
        var total = Float32(0)
        for ki in range(TOP_K):
            total += scores[Int(picks.unsafe_offset(r * TOP_K + ki)[])]
        for ki in range(TOP_K):
            var pick = Int(picks.unsafe_offset(r * TOP_K + ki)[])
            # Divide by the picks' sum, then scale, in f32; a zero sum weighs
            # zero rather than 0 / 0.
            var w = Float16(0)
            if total > Float32(0):
                w = Float16((scores[pick] / total) * ROUTED_SCALING_FACTOR)
            weights.unsafe_offset(r * TOP_K + ki)[] = w


# ===--------------------------------------------------------------------------===
# Device run
# ===--------------------------------------------------------------------------===


struct Outs(Movable):
    """One run's outputs on the host, every entry poisoned before the launch
    so an entry no thread wrote reads back as the poison."""

    var rows: Int
    var picks: List[Int32]
    var groups: List[Int32]
    var weights: List[Float16]
    var logits: List[Float32]
    var logits_h: List[Float16]
    var permuted: List[Float16]
    var order: List[UInt32]
    var restore: List[UInt32]
    var starts: List[UInt32]
    var ids: List[Int32]
    var stats: List[UInt32]

    def __init__(out self, rows: Int):
        var n = rows * TOP_K
        var nl = rows * NUM_EXPERTS
        self.rows = rows
        self.picks = List(length=n, fill=Int32(-7001))
        self.groups = List(length=n, fill=Int32(-7001))
        self.weights = List(length=n, fill=bitcast[.float16](UInt16(0x7E01)))
        self.logits = List(
            length=nl, fill=bitcast[.float32](UInt32(0x7F800001))
        )
        self.logits_h = List(length=nl, fill=bitcast[.float16](UInt16(0x7D01)))
        self.permuted = List(
            length=n * HIDDEN, fill=bitcast[.float16](UInt16(0x7D11))
        )
        self.order = List(length=n, fill=UInt32(0x7000_0001))
        self.restore = List(length=n, fill=UInt32(0x7000_0001))
        self.starts = List(length=NUM_EXPERTS + 1, fill=UInt32(0x7000_0001))
        self.ids = List(length=NUM_EXPERTS, fill=Int32(-7001))
        self.stats = List(length=2, fill=UInt32(0x7000_0001))


def _run(
    rin: ImmPointer[Float16, _],
    gw: ImmPointer[Float16, _],
    bias: ImmPointer[Float32, _],
    num_rows: Int,
    direct: Bool,
) raises -> Outs:
    """Runs the routing prefix over host operands: `_router_moe_launch`, or
    with `direct` the one-launch kernel at any row count."""
    var o = Outs(num_rows)
    var n = num_rows * TOP_K
    var nl = num_rows * NUM_EXPERTS
    with DeviceContext.qaic() as ctx:
        var rin_d = ctx.enqueue_create_buffer[.float16](num_rows * HIDDEN)
        var gw_d = ctx.enqueue_create_buffer[.float16](NUM_EXPERTS * HIDDEN)
        var bias_d = ctx.enqueue_create_buffer[.float32](NUM_EXPERTS)
        var picks_d = ctx.enqueue_create_buffer[.int32](n)
        var groups_d = ctx.enqueue_create_buffer[.int32](n)
        var weights_d = ctx.enqueue_create_buffer[.float16](n)
        var logits_d = ctx.enqueue_create_buffer[.float32](nl)
        var logits_h_d = ctx.enqueue_create_buffer[.float16](nl)
        var permuted_d = ctx.enqueue_create_buffer[.float16](n * HIDDEN)
        var order_d = ctx.enqueue_create_buffer[.uint32](n)
        var restore_d = ctx.enqueue_create_buffer[.uint32](n)
        var starts_d = ctx.enqueue_create_buffer[.uint32](NUM_EXPERTS + 1)
        var ids_d = ctx.enqueue_create_buffer[.int32](NUM_EXPERTS)
        var stats_d = ctx.enqueue_create_buffer[.uint32](2)
        ctx.enqueue_copy(rin_d, rin)
        ctx.enqueue_copy(gw_d, gw)
        ctx.enqueue_copy(bias_d, bias)
        ctx.enqueue_copy(picks_d, o.picks)
        ctx.enqueue_copy(groups_d, o.groups)
        ctx.enqueue_copy(weights_d, o.weights)
        ctx.enqueue_copy(logits_d, o.logits)
        ctx.enqueue_copy(logits_h_d, o.logits_h)
        ctx.enqueue_copy(permuted_d, o.permuted)
        ctx.enqueue_copy(order_d, o.order)
        ctx.enqueue_copy(restore_d, o.restore)
        ctx.enqueue_copy(starts_d, o.starts)
        ctx.enqueue_copy(ids_d, o.ids)
        ctx.enqueue_copy(stats_d, o.stats)
        ctx.synchronize()

        if direct:
            comptime func = minimax_m3_router_moe_kernel[
                num_cores=DRAGONFLY_NUM_CORES,
                E=NUM_EXPERTS,
                TOP_K=TOP_K,
                scaling=ROUTED_SCALING_FACTOR,
            ]
            var compiled = ctx.compile_function[func]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                compiled,
                picks_d.unsafe_ptr().as_unsafe_any_origin(),
                groups_d.unsafe_ptr().as_unsafe_any_origin(),
                weights_d.unsafe_ptr().as_unsafe_any_origin(),
                logits_d.unsafe_ptr().as_unsafe_any_origin(),
                rin_d.unsafe_ptr().as_unsafe_any_origin(),
                gw_d.unsafe_ptr().as_unsafe_any_origin(),
                bias_d.unsafe_ptr().as_unsafe_any_origin(),
                permuted_d.unsafe_ptr().as_unsafe_any_origin(),
                order_d.unsafe_ptr().as_unsafe_any_origin(),
                restore_d.unsafe_ptr().as_unsafe_any_origin(),
                starts_d.unsafe_ptr().as_unsafe_any_origin(),
                ids_d.unsafe_ptr().as_unsafe_any_origin(),
                stats_d.unsafe_ptr().as_unsafe_any_origin(),
                num_rows,
                HIDDEN,
            )
        else:
            _router_moe_launch[
                num_cores=DRAGONFLY_NUM_CORES,
                E=NUM_EXPERTS,
                TOP_K=TOP_K,
                scaling=ROUTED_SCALING_FACTOR,
            ](
                ctx,
                picks_d.unsafe_ptr().as_unsafe_any_origin(),
                groups_d.unsafe_ptr().as_unsafe_any_origin(),
                weights_d.unsafe_ptr().as_unsafe_any_origin(),
                logits_d.unsafe_ptr().as_unsafe_any_origin(),
                logits_h_d.unsafe_ptr().as_unsafe_any_origin(),
                rin_d.unsafe_ptr().as_unsafe_any_origin(),
                gw_d.unsafe_ptr().as_unsafe_any_origin(),
                bias_d.unsafe_ptr().as_unsafe_any_origin(),
                permuted_d.unsafe_ptr().as_unsafe_any_origin(),
                order_d.unsafe_ptr().as_unsafe_any_origin(),
                restore_d.unsafe_ptr().as_unsafe_any_origin(),
                starts_d.unsafe_ptr().as_unsafe_any_origin(),
                ids_d.unsafe_ptr().as_unsafe_any_origin(),
                stats_d.unsafe_ptr().as_unsafe_any_origin(),
                num_rows,
                HIDDEN,
            )
        ctx.synchronize()
        ctx.enqueue_copy(o.picks, picks_d)
        ctx.enqueue_copy(o.groups, groups_d)
        ctx.enqueue_copy(o.weights, weights_d)
        ctx.enqueue_copy(o.logits, logits_d)
        ctx.enqueue_copy(o.logits_h, logits_h_d)
        ctx.enqueue_copy(o.permuted, permuted_d)
        ctx.enqueue_copy(o.order, order_d)
        ctx.enqueue_copy(o.restore, restore_d)
        ctx.enqueue_copy(o.starts, starts_d)
        ctx.enqueue_copy(o.ids, ids_d)
        ctx.enqueue_copy(o.stats, stats_d)
        ctx.synchronize()

        _ = rin_d^
        _ = gw_d^
        _ = bias_d^
        _ = picks_d^
        _ = groups_d^
        _ = weights_d^
        _ = logits_d^
        _ = logits_h_d^
        _ = permuted_d^
        _ = order_d^
        _ = restore_d^
        _ = starts_d^
        _ = ids_d^
        _ = stats_d^
    return o^


# ===--------------------------------------------------------------------------===
# Checks
# ===--------------------------------------------------------------------------===


def _check_sort_permute(o: Outs, rin: ImmPointer[Float16, _]) -> Bool:
    """The counting sort against a host one over the kernel's own picks (a
    stable scatter by expert, as `moe_create_indices` defines it), and the
    permuted rows against `permuted[pos] == rin[order[pos] // TOP_K]`."""
    var n = o.rows * TOP_K
    for i in range(n):
        var e = Int(o.picks[i])
        if e < 0 or e >= NUM_EXPERTS:
            print("  FAIL pick", i, "is out of range:", e)
            return False
    var count = List(length=NUM_EXPERTS, fill=UInt32(0))
    for i in range(n):
        var e = Int(o.picks[i])
        count[e] = count[e] + 1
    var bad = 0
    var max_count = UInt32(0)
    var num_active = UInt32(0)
    var offset = UInt32(0)
    for e in range(NUM_EXPERTS):
        var c = count[e]
        max_count = max(max_count, c)
        if c > 0:
            num_active += 1
        if o.starts[e] != offset:
            bad += 1
        if Int(o.ids[e]) != e:
            bad += 1
        count[e] = offset
        offset += c
    if o.starts[NUM_EXPERTS] != offset:
        bad += 1
    if o.stats[0] != max_count:
        bad += 1
    if o.stats[1] != num_active:
        bad += 1
    for i in range(n):
        var e = Int(o.picks[i])
        var pos = count[e]
        count[e] = pos + 1
        if o.order[Int(pos)] != UInt32(i):
            bad += 1
        if o.restore[i] != pos:
            bad += 1
    if bad != 0:
        print("  FAIL the sort outputs differ from the host sort:", bad)
        return False

    var perm_bad = 0
    for pos in range(n):
        var src = (Int(o.order[pos]) // TOP_K) * HIDDEN
        var dst = pos * HIDDEN
        for k in range(HIDDEN):
            if _f16_bits(o.permuted[dst + k]) != _f16_bits(
                rin.unsafe_offset(src + k)[]
            ):
                perm_bad += 1
                break
    if perm_bad != 0:
        print("  FAIL permuted rows that are not the copy rule:", perm_bad)
        return False
    return True


def _check(
    label: String,
    rin: ImmPointer[Float16, _],
    gw: ImmPointer[Float16, _],
    bias: ImmPointer[Float32, _],
    num_rows: Int,
    direct: Bool = False,
    check_logits: Bool = True,
    forbid_expert: Int = -1,
    want_lead: List[Int] = [],
    want_zero_weights: Bool = False,
) raises -> Bool:
    """Runs one case and checks every output.

    `check_logits` compares the logits scratch the arm routed on against the
    serial f32 reference (the constructed rows turn it off: their logits are
    non-finite, or sums of 6144 equal terms whose serial rounding is not the
    kernel's). `forbid_expert` must not be picked; `want_lead` is the start of
    row 0's picks; `want_zero_weights` requires every weight to be exactly 0.
    """
    var decode = direct or num_rows == 1
    var n = num_rows * TOP_K
    var nl = num_rows * NUM_EXPERTS
    var o = _run(rin, gw, bias, num_rows, direct)
    var ok = True

    var ref_l = List(length=nl, fill=Float32(0))
    _ref_logits(ref_l.unsafe_ptr(), rin, gw, num_rows)
    # The decode arm's reference routes the f32 logits, the prefill arm's the
    # kernel's own fp16 ones, widened.
    var route_l = List(length=nl, fill=Float32(0))
    var l_bad = 0
    var l_worst = Float32(0)
    var scratch_bad = 0
    for i in range(nl):
        var want = ref_l[i]
        if decode:
            route_l[i] = want
            var diff = abs(o.logits[i] - want)
            l_worst = max(l_worst, diff)
            if diff > LOGIT_ABS_TOL:
                l_bad += 1
            if _f16_bits(o.logits_h[i]) != UInt16(0x7D01):
                scratch_bad += 1
        else:
            var got = Float32(o.logits_h[i])
            route_l[i] = got
            var diff = abs(got - want)
            l_worst = max(l_worst, diff)
            if diff > abs(want) * Float32(0.00390625) + LOGIT_H_ABS_TOL:
                l_bad += 1
            if _f32_bits(o.logits[i]) != UInt32(0x7F800001):
                scratch_bad += 1
    if check_logits and l_bad != 0:
        ok = False
        print("  FAIL logits over tolerance:", l_bad, "of", nl)
    if scratch_bad != 0:
        ok = False
        print("  FAIL the other arm's logits scratch was written")

    var picks_ref = List(length=n, fill=Int32(0))
    var weights_ref = List(length=n, fill=Float16(0))
    _ref_route(
        picks_ref.unsafe_ptr(),
        weights_ref.unsafe_ptr(),
        route_l.unsafe_ptr(),
        bias,
        num_rows,
    )
    var p_bad = 0
    var g_bad = 0
    var w_bad = 0
    var forbidden = 0
    var max_rel = Float32(0)
    for i in range(n):
        var pick = o.picks[i]
        if pick != picks_ref[i]:
            p_bad += 1
        if o.groups[i] != picks_ref[i]:
            g_bad += 1
        if Int(pick) == forbid_expert:
            forbidden += 1
        var rel = _weight_rel(weights_ref[i], o.weights[i])
        max_rel = max(max_rel, rel)
        if rel > REL_TOL:
            w_bad += 1
        if want_zero_weights and _f16_bits(o.weights[i]) != 0:
            w_bad += 1
    if p_bad != 0 or g_bad != 0 or w_bad != 0 or forbidden != 0:
        ok = False
        print(
            "  FAIL picks",
            p_bad,
            "groups",
            g_bad,
            "weights",
            w_bad,
            "forbidden picks",
            forbidden,
        )
    for k in range(len(want_lead)):
        if Int(o.picks[k]) != want_lead[k]:
            ok = False
            print(
                "  FAIL row 0 pick",
                k,
                "is",
                o.picks[k],
                "not",
                want_lead[k],
            )

    ok = _check_sort_permute(o, rin) and ok
    print(
        "  ",
        label,
        " rows=",
        num_rows,
        " arm=",
        "decode" if decode else "prefill",
        " row0 picks=",
        o.picks[0],
        o.picks[1],
        o.picks[2],
        o.picks[3],
        " max_rel_w=",
        max_rel,
        " max|logit diff|=",
        l_worst,
        " ->",
        "PASS" if ok else "FAIL",
    )

    return ok


# ===--------------------------------------------------------------------------===
# Cases
# ===--------------------------------------------------------------------------===


def test_decode_rows() raises -> Bool:
    """Random rows on the decode arm: one row through `_router_moe_launch`, and
    2-4 rows through the one-launch kernel directly."""
    print("== test_decode_rows ==")
    comptime ROWS = 4
    var rng = Rng(s=UInt32(0x31F1A5CE))
    var gw = List(length=NUM_EXPERTS * HIDDEN, fill=Float16(0))
    var bias = List(length=NUM_EXPERTS, fill=Float32(0))
    var rin = List(length=ROWS * HIDDEN, fill=Float16(0))
    # Scores within a few units of 0, where a sigmoid is neither saturated nor
    # flat, and a bias small enough to reorder near ties.
    _fill_f16(rng, gw.unsafe_ptr(), NUM_EXPERTS * HIDDEN, Float32(0.05))
    _fill_f32(rng, bias.unsafe_ptr(), NUM_EXPERTS, Float32(0.2))
    _fill_f16(rng, rin.unsafe_ptr(), ROWS * HIDDEN, Float32(1.0))
    var ok = _check(
        "random", rin.unsafe_ptr(), gw.unsafe_ptr(), bias.unsafe_ptr(), 1
    )
    for rows in range(2, ROWS + 1):
        ok = (
            _check(
                "random",
                rin.unsafe_ptr(),
                gw.unsafe_ptr(),
                bias.unsafe_ptr(),
                rows,
                direct=True,
            )
            and ok
        )
    return ok


def test_prefill_rows() raises -> Bool:
    """Random rows on the prefill arm: 2, 3, 4 and a 512-row chunk."""
    print("== test_prefill_rows ==")
    comptime FIRST = 9
    var rng = Rng(s=UInt32(0x9E11E5))
    var gw = List(length=NUM_EXPERTS * HIDDEN, fill=Float16(0))
    var bias = List(length=NUM_EXPERTS, fill=Float32(0))
    var rin = List(length=(FIRST + PREFILL_ROWS) * HIDDEN, fill=Float16(0))
    _fill_f16(rng, gw.unsafe_ptr(), NUM_EXPERTS * HIDDEN, Float32(0.05))
    _fill_f32(rng, bias.unsafe_ptr(), NUM_EXPERTS, Float32(0.2))
    # The short cases read the first rows and the chunk the `PREFILL_ROWS`
    # after the first `FIRST`.
    _fill_f16(
        rng, rin.unsafe_ptr(), (FIRST + PREFILL_ROWS) * HIDDEN, Float32(1.0)
    )
    var ok = True
    for rows in range(2, 5):
        ok = (
            _check(
                "random",
                rin.unsafe_ptr(),
                gw.unsafe_ptr(),
                bias.unsafe_ptr(),
                rows,
            )
            and ok
        )
    ok = (
        _check(
            "chunk",
            rin.unsafe_ptr().unsafe_offset(FIRST * HIDDEN),
            gw.unsafe_ptr(),
            bias.unsafe_ptr(),
            PREFILL_ROWS,
        )
        and ok
    )
    return ok


def test_tie_rules() raises -> Bool:
    """Experts 7 and 100 share a gate row, so their logits are bit-identical
    and the bias alone orders them; a bias of 2.0 puts both first. An exact tie
    goes to the lower index; a 5e-7 edge (two ulps of 2.0, under 1e-6) goes to
    whichever index holds it, so the rule is not simply "lower first"."""
    print("== test_tie_rules ==")
    comptime LO: Int = 7
    comptime HI: Int = 100
    comptime GAP: Float32 = 5e-7
    var rng = Rng(s=UInt32(0x7A11E5))
    var gw = List(length=NUM_EXPERTS * HIDDEN, fill=Float16(0))
    var rin = List(length=HIDDEN, fill=Float16(0))
    var bias = List(length=NUM_EXPERTS, fill=Float32(0))
    _fill_f16(rng, gw.unsafe_ptr(), NUM_EXPERTS * HIDDEN, Float32(0.05))
    for k in range(HIDDEN):
        gw[HI * HIDDEN + k] = gw[LO * HIDDEN + k]
    _fill_f16(rng, rin.unsafe_ptr(), HIDDEN, Float32(1.0))
    _fill_f32(rng, bias.unsafe_ptr(), NUM_EXPERTS, Float32(0.01))

    var ok = True
    for step in range(3):
        bias[LO] = Float32(2.0)
        bias[HI] = Float32(2.0)
        var lead: List[Int] = [LO, HI]
        if step == 1:
            bias[HI] = Float32(2.0) + GAP
            lead = [HI, LO]
        if step == 2:
            bias[LO] = Float32(2.0) + GAP
        ok = (
            _check(
                "tie step " + String(step),
                rin.unsafe_ptr(),
                gw.unsafe_ptr(),
                bias.unsafe_ptr(),
                1,
                want_lead=lead,
            )
            and ok
        )
    return ok


def test_all_equal_row() raises -> Bool:
    """Every gate row and bias equal: every biased score is bit-identical, so
    the tie rule alone orders the row, 0, 1, 2, 3, each weighing 2 / 4."""
    print("== test_all_equal_row ==")
    var rng = Rng(s=UInt32(0xA11E9A1))
    var gw = List(length=NUM_EXPERTS * HIDDEN, fill=Float16(0))
    var rin = List(length=HIDDEN, fill=Float16(0))
    var bias = List(length=NUM_EXPERTS, fill=Float32(0))
    _fill_f16(rng, gw.unsafe_ptr(), HIDDEN, Float32(0.05))
    for n in range(1, NUM_EXPERTS):
        for k in range(HIDDEN):
            gw[n * HIDDEN + k] = gw[k]
    _fill_f16(rng, rin.unsafe_ptr(), HIDDEN, Float32(1.0))
    _fill_f32(rng, bias.unsafe_ptr(), NUM_EXPERTS, Float32(0.0), Float32(0.1))
    var ok = _check(
        "all equal",
        rin.unsafe_ptr(),
        gw.unsafe_ptr(),
        bias.unsafe_ptr(),
        1,
        want_lead=[0, 1, 2, 3],
    )
    return ok


def test_floored_row() raises -> Bool:
    """Every logit at -107.5: the score must be exactly 0.

    `_LOGIT_FLOOR` clamps a logit to -88 before `exp_approx_fp32`, whose
    exponent shift wraps past about -89.1 into a score of 1. The clamped
    logit scores a subnormal, about 6e-39, so without the flush behind the
    sigmoid the four picks would renormalize four subnormals into about 0.5
    each, where the reference's f32 sigmoid has underflowed to 0 and weighs
    them 0. Experts 0-3 carry biases 0.7-1.0 and the rest 0, so the picks
    follow the bias: 3, 2, 1, 0."""
    print("== test_floored_row ==")
    # 6144 * -0.0175 = -107.5, far enough below the floor that the operand's
    # fp16 rounding cannot lift a logit back over it.
    var gw = List(length=NUM_EXPERTS * HIDDEN, fill=Float16(-0.0175))
    var rin = List(length=HIDDEN, fill=Float16(1.0))
    var bias = List(length=NUM_EXPERTS, fill=Float32(0))
    for n in range(TOP_K):
        bias[n] = Float32(0.7) + Float32(0.1) * Float32(n)
    var ok = _check(
        "floored",
        rin.unsafe_ptr(),
        gw.unsafe_ptr(),
        bias.unsafe_ptr(),
        1,
        check_logits=False,
        want_lead=[3, 2, 1, 0],
        want_zero_weights=True,
    )
    return ok


def test_nonfinite_inputs() raises -> Bool:
    """NaN and inf: the kernel must never select a NaN.

    1. A NaN hidden state in row 0 of two: every lane of that row is dead, so
       the picks are 0, 1, 2, 3 by the tie rule with weight exactly 0, and row
       1 is untouched.
    2. A NaN in expert 100's gate row, whose bias of 1.0 would put it first:
       it must never be picked.
    3. Every logit +inf: the score is exactly 1 and the bias orders the row; a
       NaN on the way would not.
    4. Every bias -inf and 5. every bias NaN: the dead-lane branches no logit
       reaches. The picks fall back to 0, 1, 2, 3 and keep their own scores.
       A -inf left in the scan would be re-selected after every live lane was
       taken."""
    print("== test_nonfinite_inputs ==")
    var rng = Rng(s=UInt32(0x1FF1A1E))
    var gw = List(length=NUM_EXPERTS * HIDDEN, fill=Float16(0))
    var bias = List(length=NUM_EXPERTS, fill=Float32(0))
    var rin = List(length=2 * HIDDEN, fill=Float16(0))
    _fill_f16(rng, gw.unsafe_ptr(), NUM_EXPERTS * HIDDEN, Float32(0.05))
    _fill_f32(rng, bias.unsafe_ptr(), NUM_EXPERTS, Float32(0.2))
    _fill_f16(rng, rin.unsafe_ptr(), 2 * HIDDEN, Float32(1.0))
    var ok = True

    rin[3] = bitcast[.float16](UInt16(0x7E00))
    ok = (
        _check(
            "NaN row",
            rin.unsafe_ptr(),
            gw.unsafe_ptr(),
            bias.unsafe_ptr(),
            2,
            direct=True,
            check_logits=False,
            want_lead=[0, 1, 2, 3],
            want_zero_weights=False,
        )
        and ok
    )
    rin[3] = Float16(0.0)

    bias[100] = Float32(1.0)
    for k in [0, 3000]:
        gw[100 * HIDDEN + k] = bitcast[.float16](UInt16(0x7E00))
    ok = (
        _check(
            "NaN expert",
            rin.unsafe_ptr(),
            gw.unsafe_ptr(),
            bias.unsafe_ptr(),
            2,
            direct=True,
            check_logits=False,
            forbid_expert=100,
        )
        and ok
    )

    _fill_f16(
        rng, gw.unsafe_ptr(), NUM_EXPERTS * HIDDEN, Float32(0.02), Float32(0.03)
    )
    _fill_f32(rng, bias.unsafe_ptr(), NUM_EXPERTS, Float32(0.2))
    for i in range(2 * HIDDEN):
        rin[i] = Float16(0.5)
    rin[11] = bitcast[.float16](UInt16(0x7C00))
    ok = (
        _check(
            "inf logits",
            rin.unsafe_ptr(),
            gw.unsafe_ptr(),
            bias.unsafe_ptr(),
            2,
            direct=True,
            check_logits=False,
        )
        and ok
    )

    _fill_f16(rng, rin.unsafe_ptr(), 2 * HIDDEN, Float32(1.0))
    _fill_f16(rng, gw.unsafe_ptr(), NUM_EXPERTS * HIDDEN, Float32(0.05))
    for n in range(NUM_EXPERTS):
        bias[n] = bitcast[.float32](UInt32(0xFF800000))
    ok = (
        _check(
            "all -inf bias",
            rin.unsafe_ptr(),
            gw.unsafe_ptr(),
            bias.unsafe_ptr(),
            1,
            want_lead=[0, 1, 2, 3],
        )
        and ok
    )
    for n in range(NUM_EXPERTS):
        bias[n] = bitcast[.float32](UInt32(0x7FC00000))
    ok = (
        _check(
            "all NaN bias",
            rin.unsafe_ptr(),
            gw.unsafe_ptr(),
            bias.unsafe_ptr(),
            1,
            want_lead=[0, 1, 2, 3],
        )
        and ok
    )

    return ok


@inline(.always)
def _kernel_sigmoid(x: Float32, flushed: Bool = True) -> Float32:
    """`_router_row`'s sigmoid, one lane: the logit clamped at the floor, and
    with `flushed` a floored logit's score set to 0."""
    var floored = x < _LOGIT_FLOOR
    var c = _LOGIT_FLOOR if floored else x
    var one = SIMD[.float32, 1](1.0)
    var s = (one / (one + exp_approx_fp32(SIMD[.float32, 1](-c))))[0]
    return Float32(0) if flushed and floored else s


def test_sigmoid_approx() -> Bool:
    """`_router_row`'s f32 sigmoid on the host, against f64.

    Within 2e-4 relative over [-20, 20], the bound REL_TOL is budgeted from.
    At the floor the clamp alone scores a nonzero subnormal (what the flush
    removes, so the flush is doing work), the reference underflows below the
    floor, and both ends saturate to exactly 0 and 1."""
    print("== test_sigmoid_approx ==")
    var ok = True
    var clamped = _kernel_sigmoid(_LOGIT_FLOOR, flushed=False)
    if clamped == Float32(0) or clamped > Float32(1e-35):
        print("  FAIL the clamp's score at the floor is", clamped)
        ok = False
    if REF_SIGMOID_ZERO >= _LOGIT_FLOOR:
        print("  FAIL the reference's underflow is not below the floor")
        ok = False

    var worst = Float64(0)
    comptime steps = 40001
    for i in range(steps):
        var x = Float32(-20.0 + 40.0 * Float64(i) / Float64(steps - 1))
        var want = 1.0 / (1.0 + std_exp(-Float64(x)))
        worst = max(worst, abs(Float64(_kernel_sigmoid(x)) / want - 1.0))
    print("  max relative error over [-20, 20]:", worst, "(bound 2e-4)")
    if not (worst < 2e-4):
        ok = False

    var pos_inf = bitcast[.float32](UInt32(0x7F800000))
    if (
        _kernel_sigmoid(Float32(-100.0)) != Float32(0)
        or _kernel_sigmoid(Float32(-1e30)) != Float32(0)
        or Float16(_kernel_sigmoid(Float32(100.0))) != Float16(1)
        or Float16(_kernel_sigmoid(pos_inf)) != Float16(1)
    ):
        print("  FAIL a saturation end is not its exact limit")
        ok = False
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def main() raises:
    var names: List[String] = [
        "decode_rows",
        "prefill_rows",
        "tie_rules",
        "all_equal_row",
        "floored_row",
        "nonfinite_inputs",
        "sigmoid_approx",
    ]
    var results: List[Bool] = [
        test_decode_rows(),
        test_prefill_rows(),
        test_tie_rules(),
        test_all_equal_row(),
        test_floored_row(),
        test_nonfinite_inputs(),
        test_sigmoid_approx(),
    ]
    print("")
    print("==== summary ====")
    var all_ok = True
    for i in range(len(names)):
        print("  ", names[i], ":", "PASS" if results[i] else "FAIL")
        all_ok = all_ok and results[i]
    if not all_ok:
        exit(1)
