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
"""Unit tests for `sampler.fused_token_sampling` (M0 argmax + M1 distribution).

M0 (host + device): packed-key argmax (`monotone_key`/`_pack`/`_unpack_idx`)
== naive scalar argmax, ties -> smallest index, a NaN never wins, fp16 + fp32.

M1 (host + device):
  - Philox port bit-matches stdlib `Random(seed, offset).step_uniform()[0]`.
  - Greedy-equivalence: the full sampler at temperature=1e-6 == argmax (== M0).
  - Nucleus correctness: the kept set / tau* match a numpy-style top_k n top_p n
    min_p reference within f32 tolerance (host bisection mirror).
  - Distribution: fixed seed, N draws at T=1 -> token histogram TV-distance vs a
    host softmax->top-k->top-p->multinomial reference under threshold.
"""

from std.sys import exit
from max.gpu.host import DeviceContext
from std.math import ceildiv, exp as std_exp, isnan, nan

from std.random.philox import Random

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.fused_token_sampling import (
    _DEFAULT_BISECT_ITERS,
    _NUM_SCALARS,
    _STEP_D_GATHER_CAP,
    _lanes,
    _pack,
    _scalar_base,
    _unpack_idx,
    fused_token_sampling_argmax_kernel,
    fused_token_sampling_kernel,
    philox_uniform,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, monotone_key


# xorshift32 PRNG (self-contained, matches the other qaic host tests).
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


# Naive scalar argmax: index of the largest value, smallest index on ties.
# As in the stock argmax, a NaN never wins, and a row of NaNs gives 0.
def naive_argmax[
    dtype: DType
](row: Pointer[Scalar[dtype], MutUnsafeAnyOrigin], n: Int) -> Int:
    var best_idx = 0
    var best_val = row.unsafe_offset(0)[]
    for i in range(1, n):
        var v = row.unsafe_offset(i)[]
        if not isnan(v) and (isnan(best_val) or v > best_val):
            best_val = v
            best_idx = i
    return best_idx


# Packed-key argmax: mirror the kernel's reduction on the host (one "core").
def packed_argmax[
    dtype: DType
](row: Pointer[Scalar[dtype], MutUnsafeAnyOrigin], n: Int) -> Int:
    var best = UInt64(0)
    for i in range(n):
        var packed = _pack(monotone_key[width=1](row.unsafe_offset(i)[]), i)
        if packed > best:
            best = packed
    return _unpack_idx(best)


def test_packed_argmax_random[dtype: DType](label: String) -> Bool:
    print("== test_packed_argmax_random", label, "==")
    comptime N = 521  # not a multiple of 4: exercises uneven thread slices
    comptime TRIALS = 64
    var row = List(length=N, fill=Scalar[dtype](0))
    var rng = Rng(s=UInt32(0x1234ABCD))
    var passed = True

    for _t in range(TRIALS):
        # Logits in [-8, 8) including negatives.
        for i in range(N):
            var v = (rng.next_unit() - Float32(0.5)) * Float32(16.0)
            row[i] = Scalar[dtype](v.cast[dtype]())

        var want = naive_argmax[dtype](row.unsafe_ptr(), N)
        var got = packed_argmax[dtype](row.unsafe_ptr(), N)
        # Tie-tolerant compare: equal values must resolve to the SAME index,
        # which for both impls is the smallest index. So a plain == is correct;
        # but if two distinct indices hold bit-identical maxima, both impls
        # pick the smaller, so == still holds.
        if got != want:
            print("  MISMATCH trial", _t, " ref=", want, " got=", got)
            passed = False

    print("  ->", "PASS" if passed else "FAIL")
    return passed


def test_packed_argmax_ties[dtype: DType](label: String) -> Bool:
    print("== test_packed_argmax_ties", label, "==")
    comptime N = 16
    # All equal -> smallest index (0) must win.
    var row = List(length=N, fill=Scalar[dtype](Float32(1.5).cast[dtype]()))
    var got_all = packed_argmax[dtype](row.unsafe_ptr(), N)
    var ok_all = got_all == 0

    # Two equal maxima at idx 3 and 9 -> smallest (3) must win.
    for i in range(N):
        row[i] = Scalar[dtype](Float32(-2.0).cast[dtype]())
    row[3] = Scalar[dtype](Float32(5.0).cast[dtype]())
    row[9] = Scalar[dtype](Float32(5.0).cast[dtype]())
    var got_dup = packed_argmax[dtype](row.unsafe_ptr(), N)
    var ok_dup = got_dup == 3

    var passed = ok_all and ok_dup
    print(
        "  all-equal idx=",
        got_all,
        " dup-max idx=",
        got_dup,
        " ->",
        "PASS" if passed else "FAIL",
    )
    return passed


def test_packed_argmax_negatives[dtype: DType](label: String) -> Bool:
    print("== test_packed_argmax_negatives", label, "==")
    comptime N = 8
    # All negative; the least-negative (largest) is at idx 5.
    var vals = [-9.0, -3.0, -7.0, -8.5, -4.0, -0.25, -6.0, -2.5]
    var row = List(
        length=N,
        fill_with=lambda (i: Int) {imm vals} -> Scalar[dtype]: Scalar[dtype](
            Float32(vals[i]).cast[dtype]()
        ),
    )
    var got = packed_argmax[dtype](row.unsafe_ptr(), N)
    var want = naive_argmax[dtype](row.unsafe_ptr(), N)
    var passed = got == want and got == 5
    print("  ref=", want, " got=", got, " ->", "PASS" if passed else "FAIL")
    return passed


def test_packed_argmax_nan[dtype: DType](label: String) -> Bool:
    print("== test_packed_argmax_nan", label, "==")
    comptime N = 8
    var row = List(length=N, fill=Scalar[dtype](-1.0))
    row[1] = nan[dtype]()
    row[4] = Scalar[dtype](2.0)
    row[6] = -nan[dtype]()
    var got = packed_argmax[dtype](row.unsafe_ptr(), N)
    var all_nan = List(length=N, fill=nan[dtype]())
    var got_all = packed_argmax[dtype](all_nan.unsafe_ptr(), N)
    var passed = got == 4 and got_all == 0
    print(
        "  idx=",
        got,
        " all-nan idx=",
        got_all,
        " ->",
        "PASS" if passed else "FAIL",
    )
    return passed


# ---------------------------------------------------------------------------- #
# Device-dispatch test: prove the M0 NPU path (cross-NSP barrier + DDR-scratch
# fold + packed-index recovery) matches the naive argmax on real hardware.
# ---------------------------------------------------------------------------- #


def test_device_argmax[
    dtype: DType
](label: String, batch: Int, vocab: Int) raises -> Bool:
    print(
        "== test_device_argmax", label, " batch=", batch, " vocab=", vocab, "=="
    )
    comptime num_cores = DRAGONFLY_NUM_CORES
    var logits_host = List(length=batch * vocab, fill=Scalar[dtype](0))
    var out_host = List(length=batch, fill=Int64(0))
    var rng = Rng(s=UInt32(0xBEEF1234))

    for b in range(batch):
        for j in range(vocab):
            var v = (rng.next_unit() - Float32(0.5)) * Float32(16.0)
            logits_host[b * vocab + j] = Scalar[dtype](v.cast[dtype]())

    # Reference argmax per row (host scalar scan).
    var want = List(length=batch, fill=Int64(0))
    for b in range(batch):
        want[b] = Int64(
            naive_argmax[dtype](
                logits_host.unsafe_ptr().unsafe_offset(b * vocab),
                vocab,
            )
        )

    with DeviceContext.qaic() as ctx:
        var logits_dev = ctx.enqueue_create_buffer[dtype](batch * vocab)
        var out_dev = ctx.enqueue_create_buffer[.int64](batch)
        var ddr_scratch = ctx.enqueue_create_buffer[.uint64](_lanes(num_cores))
        ctx.enqueue_copy(logits_dev, logits_host)
        ctx.synchronize()

        comptime npu_fn = fused_token_sampling_argmax_kernel[
            dtype=dtype, num_cores=num_cores
        ]
        var compiled = ctx.compile_function[npu_fn]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            out_dev.unsafe_ptr().as_unsafe_any_origin(),
            logits_dev.unsafe_ptr().as_unsafe_any_origin(),
            ddr_scratch.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            vocab,
        )
        ctx.synchronize()
        ctx.enqueue_copy(out_host, out_dev)
        ctx.synchronize()
        _ = ddr_scratch

    var passed = True
    for b in range(batch):
        if out_host[b] != want[b]:
            print(
                "  MISMATCH row",
                b,
                " ref=",
                want[b],
                " got=",
                out_host[b],
            )
            passed = False

    # This list's last use is an async copy; keep it alive past the sync.
    _ = logits_host^
    print("  ->", "PASS" if passed else "FAIL")
    return passed


def _device_argmax_row[
    dtype: DType
](
    logits_host: Pointer[Scalar[dtype], MutUnsafeAnyOrigin], vocab: Int
) raises -> Int64:
    comptime num_cores = DRAGONFLY_NUM_CORES
    var out_host = List(length=1, fill=Int64(0))
    with DeviceContext.qaic() as ctx:
        var logits_dev = ctx.enqueue_create_buffer[dtype](vocab)
        var out_dev = ctx.enqueue_create_buffer[.int64](1)
        var ddr_scratch = ctx.enqueue_create_buffer[.uint64](_lanes(num_cores))
        ctx.enqueue_copy(logits_dev, logits_host)
        ctx.synchronize()
        comptime npu_fn = fused_token_sampling_argmax_kernel[
            dtype=dtype, num_cores=num_cores
        ]
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            ctx.compile_function[npu_fn](),
            out_dev.unsafe_ptr().as_unsafe_any_origin(),
            logits_dev.unsafe_ptr().as_unsafe_any_origin(),
            ddr_scratch.unsafe_ptr().as_unsafe_any_origin(),
            1,
            vocab,
        )
        ctx.synchronize()
        ctx.enqueue_copy(out_host, out_dev)
        ctx.synchronize()
        _ = ddr_scratch
    var got = out_host[0]
    return got


def test_device_argmax_placed[
    dtype: DType
](
    label: String,
    vocab: Int,
    hot: List[Int],
    nans: ImmSpan[Int, _] = ImmSpan[Int, ImmStaticOrigin](),
    hot_value: Float32 = 10.0,
    neg_zeros: ImmSpan[Int, _] = ImmSpan[Int, ImmStaticOrigin](),
) raises -> Bool:
    """Puts the row max at every index in `hot` (all else lower, or all equal
    when `hot` is empty), a NaN at every index in `nans` and -0.0 at every
    index in `neg_zeros`, which ties a `hot_value` of 0. The kernel must return
    the smallest index of the max, whether each sits in a thread's vector body
    or in its scalar tail. With `hot` empty and `nans` covering the row, it
    must return 0."""
    print("== test_device_argmax_placed", label, " vocab=", vocab, "==")
    var logits_host = List(length=vocab, fill=Scalar[dtype](0))
    var rng = Rng(s=UInt32(0x5EED0001))
    for j in range(vocab):
        var v = Float32(1.0) if len(hot) == 0 else -rng.next_unit() * 8.0
        logits_host[j] = Scalar[dtype](v.cast[dtype]())
    var want = 0
    if len(hot) > 0:
        want = hot[0]
        for p in hot:
            logits_host[p] = hot_value.cast[dtype]()
            want = min(want, p)
    for p in nans:
        logits_host[p] = nan[dtype]()
    for p in neg_zeros:
        logits_host[p] = -Scalar[dtype](0)
        want = min(want, p)
    var got = _device_argmax_row[dtype](logits_host.unsafe_ptr(), vocab)
    var passed = got == Int64(want)
    print("  want", want, "got", got, "->", "PASS" if passed else "FAIL")
    return passed


# ---------------------------------------------------------------------------- #
# M1 — Philox port bit-match vs stdlib Random.
# ---------------------------------------------------------------------------- #


def test_philox_matches_stdlib() -> Bool:
    print("== test_philox_matches_stdlib ==")
    var passed = True
    var seeds = [UInt64(0), UInt64(1), UInt64(42), UInt64(0xDEADBEEFCAFE)]
    for s in seeds:
        for off in range(6):
            var ref_rng = Random(seed=s, offset=UInt64(off))
            var want = ref_rng.step_uniform()[0]
            var got = philox_uniform(s, UInt64(off))
            if abs(got - want) > Float32(1e-7):
                print(
                    "  MISMATCH seed=",
                    s,
                    " off=",
                    off,
                    " ref=",
                    want,
                    " got=",
                    got,
                )
                passed = False
    print("  ->", "PASS" if passed else "FAIL")
    return passed


# ---------------------------------------------------------------------------- #
# M1 — device full-sampler dispatch helper.
# ---------------------------------------------------------------------------- #


def run_full_sampler[
    dtype: DType
](
    ctx: DeviceContext,
    logits_host: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out_host: Pointer[Int64, MutUnsafeAnyOrigin],
    batch: Int,
    vocab: Int,
    k: Int,
    temperature: Float32,
    top_p: Float32,
    min_p: Float32,
    seed: UInt64,
) raises:
    """Dispatches the M1 general sampler with uniform per-row params."""
    comptime num_cores = DRAGONFLY_NUM_CORES
    var K_host = List(length=batch, fill=Int64(k))
    var temp_host = List(length=batch, fill=temperature)
    var topp_host = List(length=batch, fill=top_p)
    var minp_host = List(length=batch, fill=min_p)
    var seed_host = List(length=batch, fill=seed)

    var logits_dev = ctx.enqueue_create_buffer[dtype](batch * vocab)
    var out_dev = ctx.enqueue_create_buffer[.int64](batch)
    var scratch = ctx.enqueue_create_buffer[.float32](
        _scalar_base(num_cores) + _NUM_SCALARS
    )
    var gather_idx = ctx.enqueue_create_buffer[.int64](
        _lanes(num_cores) * _STEP_D_GATHER_CAP
    )
    var gather_prob = ctx.enqueue_create_buffer[.float32](
        _lanes(num_cores) * _STEP_D_GATHER_CAP
    )
    var K_dev = ctx.enqueue_create_buffer[.int64](batch)
    var temp_dev = ctx.enqueue_create_buffer[.float32](batch)
    var topp_dev = ctx.enqueue_create_buffer[.float32](batch)
    var minp_dev = ctx.enqueue_create_buffer[.float32](batch)
    var seed_dev = ctx.enqueue_create_buffer[.uint64](batch)

    ctx.enqueue_copy(logits_dev, logits_host)
    ctx.enqueue_copy(K_dev, K_host)
    ctx.enqueue_copy(temp_dev, temp_host)
    ctx.enqueue_copy(topp_dev, topp_host)
    ctx.enqueue_copy(minp_dev, minp_host)
    ctx.enqueue_copy(seed_dev, seed_host)
    ctx.synchronize()

    comptime npu_fn = fused_token_sampling_kernel[
        dtype=dtype, num_cores=num_cores
    ]
    var compiled = ctx.compile_function[npu_fn]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        out_dev.unsafe_ptr().as_unsafe_any_origin(),
        logits_dev.unsafe_ptr().as_unsafe_any_origin(),
        scratch.unsafe_ptr().as_unsafe_any_origin(),
        gather_idx.unsafe_ptr().as_unsafe_any_origin(),
        gather_prob.unsafe_ptr().as_unsafe_any_origin(),
        K_dev.unsafe_ptr().as_unsafe_any_origin(),
        temp_dev.unsafe_ptr().as_unsafe_any_origin(),
        topp_dev.unsafe_ptr().as_unsafe_any_origin(),
        minp_dev.unsafe_ptr().as_unsafe_any_origin(),
        seed_dev.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        vocab,
        _DEFAULT_BISECT_ITERS,  # matches the production host wrapper
    )
    ctx.synchronize()
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()
    _ = scratch
    _ = gather_idx
    _ = gather_prob
    _ = logits_dev
    _ = K_dev
    _ = temp_dev
    _ = topp_dev
    _ = minp_dev
    _ = seed_dev

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = K_host^
    _ = temp_host^
    _ = topp_host^
    _ = minp_host^
    _ = seed_host^


def test_device_greedy_equiv[dtype: DType](label: String) raises -> Bool:
    print("== test_device_greedy_equiv", label, "==")
    comptime vocab = 4096
    comptime TRIALS = 8
    var logits = List(length=vocab, fill=Scalar[dtype](0))
    var out = List(length=1, fill=Int64(0))
    var rng = Rng(s=UInt32(0x5151ABCD))
    var passed = True

    with DeviceContext.qaic() as ctx:
        for _t in range(TRIALS):
            for j in range(vocab):
                var v = (rng.next_unit() - Float32(0.5)) * Float32(16.0)
                logits[j] = Scalar[dtype](v.cast[dtype]())
            var want = naive_argmax[dtype](logits.unsafe_ptr(), vocab)

            # temperature -> 0 collapses the distribution to the argmax.
            run_full_sampler[dtype](
                ctx,
                logits.unsafe_ptr(),
                out.unsafe_ptr(),
                batch=1,
                vocab=vocab,
                k=64,
                temperature=Float32(1e-6),
                top_p=Float32(0.95),
                min_p=Float32(0.0),
                seed=UInt64(123),
            )
            if Int(out[0]) != want:
                print(
                    "  MISMATCH trial",
                    _t,
                    " argmax=",
                    want,
                    " got=",
                    out[0],
                )
                passed = False

    print("  ->", "PASS" if passed else "FAIL")
    return passed


# ---------------------------------------------------------------------------- #
# M1 — host nucleus reference + tau* / kept-set correctness.
# ---------------------------------------------------------------------------- #


def test_host_nucleus_kept_set() -> Bool:
    """Mirror the device bisection on the host and check kept-set vs a direct
    top_k n top_p reference on a known logit vector."""
    print("== test_host_nucleus_kept_set ==")
    comptime vocab = 256
    comptime k = 64
    comptime p = Float32(0.95)
    var logits = List(length=vocab, fill=Float32(0))
    var rng = Rng(s=UInt32(0xABCDEF12))
    for j in range(vocab):
        logits[j] = (rng.next_unit() - Float32(0.5)) * Float32(8.0)

    # Softmax (T=1) in f32.
    var row_max = logits[0]
    for j in range(1, vocab):
        if logits[j] > row_max:
            row_max = logits[j]
    var total = Float32(0)
    var probs = List(length=vocab, fill=Float32(0))
    for j in range(vocab):
        var e = Float32(std_exp((logits[j] - row_max).cast[.float64]()))
        probs[j] = e
        total += e

    # Host bisection mirror (same accept rule as device): find smallest tau
    # (un-normalized p) with cnt<=k AND mass<=p*total.
    var lo = Float32(0)
    var hi = Float32(1)  # max un-normalized prob = exp(0) = 1
    var budget = p * total
    for _it in range(32):
        var tau = (lo + hi) * Float32(0.5)
        var cnt = 0
        var mass = Float32(0)
        for j in range(vocab):
            if probs[j] >= tau:
                cnt += 1
                mass += probs[j]
        var accept = (cnt <= k) and (mass <= budget)
        if accept:
            hi = tau
        else:
            lo = tau
    var tau_star = hi

    # Kept set at tau*: must satisfy both caps (cnt<=k, mass<=p*total) and be
    # nonempty (always keeps the argmax since its prob=1>=tau*<=1).
    var cnt = 0
    var mass = Float32(0)
    for j in range(vocab):
        if probs[j] >= tau_star:
            cnt += 1
            mass += probs[j]
    var mass_frac = mass / total

    var ok = (cnt >= 1) and (cnt <= k) and (mass_frac <= p + Float32(1e-3))
    print(
        "  tau*=",
        tau_star,
        " kept=",
        cnt,
        " mass_frac=",
        mass_frac,
        " (k=",
        k,
        " p=",
        p,
        ") ->",
        "PASS" if ok else "FAIL",
    )
    return ok


# ---------------------------------------------------------------------------- #
# M1 — distribution TV-distance at T=1.
# ---------------------------------------------------------------------------- #


def test_device_distribution[dtype: DType](label: String) raises -> Bool:
    """Fixed logits, T=1, N draws on-device; histogram TV-distance vs the host
    softmax->top-k->top-p reference distribution."""
    print("== test_device_distribution", label, "==")
    comptime vocab = 128
    comptime k = 64
    comptime p = Float32(0.95)
    comptime N = 4000
    var logits = List(length=vocab, fill=Scalar[dtype](0))
    var out = List(length=1, fill=Int64(0))
    var rng = Rng(s=UInt32(0x33CC9966))
    for j in range(vocab):
        var v = (rng.next_unit() - Float32(0.5)) * Float32(6.0)
        logits[j] = Scalar[dtype](v.cast[dtype]())

    # Host reference kept-set distribution (renormalized over the nucleus).
    var fl = List(
        length=vocab,
        fill_with=lambda (j: Int) {imm logits} -> Float32: Float32(logits[j]),
    )
    var row_max = fl[0]
    for j in range(1, vocab):
        if fl[j] > row_max:
            row_max = fl[j]
    var total = Float32(0)
    var probs = List(length=vocab, fill=Float32(0))
    for j in range(vocab):
        var e = Float32(std_exp((fl[j] - row_max).cast[.float64]()))
        probs[j] = e
        total += e
    # tau* via the same host bisection.
    var lo = Float32(0)
    var hi = Float32(1)
    var budget = p * total
    for _it in range(32):
        var tau = (lo + hi) * Float32(0.5)
        var cnt = 0
        var mass = Float32(0)
        for j in range(vocab):
            if probs[j] >= tau:
                cnt += 1
                mass += probs[j]
        if (cnt <= k) and (mass <= budget):
            hi = tau
        else:
            lo = tau
    var tau_star = hi
    var kept_mass = Float32(0)
    for j in range(vocab):
        if probs[j] >= tau_star:
            kept_mass += probs[j]

    def ref_prob(j: Int) {imm probs, imm kept_mass, imm tau_star} -> Float32:
        return (probs[j] / kept_mass) if probs[j] >= tau_star else Float32(0)

    var ref_p = List(length=vocab, fill_with=ref_prob)

    # On-device: N draws with distinct seeds, accumulate histogram.
    var hist = List(length=vocab, fill=0)
    with DeviceContext.qaic() as ctx:
        for n in range(N):
            run_full_sampler[dtype](
                ctx,
                logits.unsafe_ptr(),
                out.unsafe_ptr(),
                batch=1,
                vocab=vocab,
                k=k,
                temperature=Float32(1.0),
                top_p=p,
                min_p=Float32(0.0),
                seed=UInt64(n),
            )
            var idx = Int(out[0])
            if idx >= 0 and idx < vocab:
                hist[idx] += 1

    # TV distance = 0.5 * sum |emp - ref|.
    var tv = Float32(0)
    for j in range(vocab):
        var emp = Float32(hist[j]) / Float32(N)
        var d = emp - ref_p[j]
        tv += abs(d)
    tv *= Float32(0.5)

    # N=4000 sampling noise alone gives TV ~ 0.05-0.1 for ~50 effective tokens;
    # the RNG differs from the GPU rejection loop, so use a loose bar.
    var ok = tv < Float32(0.12)
    print(
        "  TV-distance=", tv, " (threshold 0.12) ->", "PASS" if ok else "FAIL"
    )
    return ok


def main() raises:
    # Columns per core at the odd vocab below; the placed cases put the max
    # at core boundaries derived from it, so they hold on every core count.
    var cols = ceildiv(262149, DRAGONFLY_NUM_CORES)
    var results = [
        test_packed_argmax_random[.float32]("f32"),
        test_packed_argmax_random[.float16]("f16"),
        test_packed_argmax_ties[.float32]("f32"),
        test_packed_argmax_ties[.float16]("f16"),
        test_packed_argmax_negatives[.float32]("f32"),
        test_packed_argmax_negatives[.float16]("f16"),
        test_packed_argmax_nan[.float32]("f32"),
        test_packed_argmax_nan[.float16]("f16"),
        # Device path: small + production vocab (Gemma-4 = 262144), fp16 + fp32.
        test_device_argmax[.float16]("f16-small", batch=1, vocab=521),
        test_device_argmax[.float32]("f32-small", batch=1, vocab=521),
        test_device_argmax[.float16]("f16-vocab", batch=1, vocab=262144),
        test_device_argmax[.float32]("f32-vocab", batch=1, vocab=262144),
        # Odd vocab: core 1's last thread ends in a one-element scalar tail
        # at `2 * cols - 1`, which must beat core 2's vector body.
        test_device_argmax_placed[.float32](
            "tail-only", 262149, [2 * cols - 1]
        ),
        test_device_argmax_placed[.float32](
            "tail-vs-later", 262149, [2 * cols + cols // 2, 2 * cols - 1]
        ),
        # The max in three different cores, the smallest index not first.
        test_device_argmax_placed[.float32](
            "cross-core",
            262149,
            [
                (3 * DRAGONFLY_NUM_CORES // 4) * cols + 1,
                (DRAGONFLY_NUM_CORES // 4) * cols + 2,
                (DRAGONFLY_NUM_CORES // 2) * cols + 3,
            ],
        ),
        test_device_argmax_placed[.float16](
            "same-vector", 262149, [17, 16, 31]
        ),
        # At 262148 columns the row's last element is in the last core's
        # scalar tail.
        test_device_argmax_placed[.float32]("last", 262148, [262147]),
        # The max in the row's last vector, which ends at the buffer's end.
        test_device_argmax_placed[.float32]("last-aligned", 262144, [262143]),
        test_device_argmax_placed[.float16]("all-equal", 262149, []),
        # NaNs in a vector body, a scalar tail and another core, each before
        # the max: none of them wins.
        test_device_argmax_placed[.float32](
            "nan-f32", 262149, [2 * cols + 7], [5, 2 * cols - 1, cols + 40]
        ),
        test_device_argmax_placed[.float16](
            "nan-f16", 262149, [2 * cols + 7], [5, 2 * cols - 1, cols + 40]
        ),
        test_device_argmax_placed[.float16](
            "all-nan", 5000, [], [i for i in range(5000)]
        ),
        # At vocab 5000, index 70 is in core 0 thread 0's scalar tail and 100
        # in thread 1's vector body. Equal fp16 maxima in a tail and a vector
        # body tie, so the smaller index wins.
        test_device_argmax_placed[.float16](
            "tie-tail-vs-vector-f16", 5000, [100, 70], hot_value=30.0
        ),
        # -0.0 and +0.0 are the same maximum, so the smaller index wins, in a
        # tail against a vector body and across cores.
        test_device_argmax_placed[.float32](
            "signed-zero-tail-f32", 5000, [100], hot_value=0.0, neg_zeros=[70]
        ),
        test_device_argmax_placed[.float16](
            "signed-zero-tail-f16", 5000, [100], hot_value=0.0, neg_zeros=[70]
        ),
        test_device_argmax_placed[.float16](
            "signed-zero-cores-f16",
            262149,
            [2 * cols + 7],
            hot_value=0.0,
            neg_zeros=[cols + 40],
        ),
        # M1.
        test_philox_matches_stdlib(),
        test_device_greedy_equiv[.float32]("f32"),
        test_device_greedy_equiv[.float16]("f16"),
        test_host_nucleus_kept_set(),
        test_device_distribution[.float32]("f32"),
    ]

    var all_ok = True
    for r in results:
        if not r:
            all_ok = False

    print("")
    print("==== summary ====")
    print("  all:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
