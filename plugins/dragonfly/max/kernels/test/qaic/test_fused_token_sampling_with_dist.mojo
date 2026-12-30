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
"""Device tests for `sampler.fused_token_sampling_with_dist`.

The stock kernel has no CPU path, so the reference is a host float64 softmax
with the kernel's own kept-set rule. The filtered cases use logits with wide
gaps at the cutoff, where the kept set does not depend on the precision of the
kernel's threshold search.

Each case also checks the draw against the stock rule: one inverse-CDF walk in
token order over the returned distribution, with the first uniform of
`Random(seed, offset=0)`.
"""

from std.math import exp as std_exp
from std.random.philox import Random
from std.sys import exit
from std.utils.numerics import neg_inf

from max.gpu.host import DeviceContext

from builtin_kernels.qaic.fused_token_sampling import (
    _DEFAULT_BISECT_ITERS,
    _NUM_SCALARS,
    _scalar_base,
)
from builtin_kernels.qaic.fused_token_sampling_with_dist import (
    fused_token_sampling_with_dist_kernel,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max import NPUExecutionConfiguration

# The device exp is an approximation, so a returned distribution is compared
# with the float64 reference by total variation.
comptime _TV_TOLERANCE: Float32 = 0.01
comptime _SUM_TOLERANCE: Float32 = 2e-3
# The kernel walks unnormalized float32 values and the check walks the
# normalized ones, so the two can disagree by rounding at a boundary.
comptime _CDF_TOLERANCE: Float32 = 1e-4


@fieldwise_init
struct Rng(Copyable, Movable):
    """Runs xorshift32, as the other qaic host tests use."""

    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def run_with_dist[
    dtype: DType
](
    ctx: DeviceContext,
    logits_host: ImmPointer[Scalar[dtype], _],
    tokens_host: MutPointer[Int64, _],
    dist_host: MutPointer[Float32, _],
    batch: Int,
    vocab: Int,
    k: Int,
    temperature: Float32,
    top_p: Float32,
    first_seed: UInt64,
) raises:
    """Runs the kernel with one `k`, temperature and `top_p` for every row,
    and seed `first_seed + row`."""
    comptime num_cores = DRAGONFLY_NUM_CORES
    var K_host = List[Int64](length=batch, fill=0)
    var temp_host = List[Float32](length=batch, fill=0)
    var topp_host = List[Float32](length=batch, fill=0)
    var seed_host = List[UInt64](length=batch, fill=0)
    for b in range(batch):
        K_host[b] = Int64(k)
        temp_host[b] = temperature
        topp_host[b] = top_p
        seed_host[b] = first_seed + UInt64(b)

    var logits_dev = ctx.enqueue_create_buffer[dtype](batch * vocab)
    var tokens_dev = ctx.enqueue_create_buffer[.int64](batch)
    var dist_dev = ctx.enqueue_create_buffer[.float32](batch * vocab)
    var scratch = ctx.enqueue_create_buffer[.float32](
        _scalar_base(num_cores) + _NUM_SCALARS
    )
    var K_dev = ctx.enqueue_create_buffer[.int64](batch)
    var temp_dev = ctx.enqueue_create_buffer[.float32](batch)
    var topp_dev = ctx.enqueue_create_buffer[.float32](batch)
    var seed_dev = ctx.enqueue_create_buffer[.uint64](batch)

    ctx.enqueue_copy(logits_dev, logits_host)
    ctx.enqueue_copy(K_dev, K_host.unsafe_ptr())
    ctx.enqueue_copy(temp_dev, temp_host.unsafe_ptr())
    ctx.enqueue_copy(topp_dev, topp_host.unsafe_ptr())
    ctx.enqueue_copy(seed_dev, seed_host.unsafe_ptr())
    ctx.synchronize()
    # The copies read these lists after their last use; keep them alive past
    # the sync.
    _ = K_host^
    _ = temp_host^
    _ = topp_host^
    _ = seed_host^

    comptime npu_fn = fused_token_sampling_with_dist_kernel[
        dtype=dtype, num_cores=num_cores
    ]
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        ctx.compile_function[npu_fn](),
        tokens_dev.unsafe_ptr().as_unsafe_any_origin(),
        dist_dev.unsafe_ptr().as_unsafe_any_origin(),
        logits_dev.unsafe_ptr().as_unsafe_any_origin(),
        scratch.unsafe_ptr().as_unsafe_any_origin(),
        K_dev.unsafe_ptr().as_unsafe_any_origin(),
        temp_dev.unsafe_ptr().as_unsafe_any_origin(),
        topp_dev.unsafe_ptr().as_unsafe_any_origin(),
        seed_dev.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        vocab,
        -1,
        _DEFAULT_BISECT_ITERS,
    )
    ctx.synchronize()
    ctx.enqueue_copy(tokens_host, tokens_dev)
    ctx.enqueue_copy(dist_host, dist_dev)
    ctx.synchronize()
    _ = logits_dev
    _ = scratch
    _ = K_dev
    _ = temp_dev
    _ = topp_dev
    _ = seed_dev


def host_reference[
    dtype: DType
](
    logits: ImmPointer[Scalar[dtype], _],
    ref_dist: MutPointer[Float32, _],
    vocab: Int,
    k: Int,
    temperature: Float32,
    top_p: Float32,
):
    """Writes the reference distribution of one row to `ref_dist`.

    The kept set is the largest `{p_i >= tau}` with at most `k` tokens and at
    most `top_p` of the mass, or every token when neither filter is on.
    """
    var inv_t = Float64(1) / Float64(max(temperature, Float32(1e-6)))
    var probs = List[Float64](length=vocab, fill=0)
    var row_max = Float64(logits.unsafe_offset(0)[].cast[.float64]()) * inv_t
    for j in range(1, vocab):
        row_max = max(
            row_max, Float64(logits.unsafe_offset(j)[].cast[.float64]()) * inv_t
        )
    var total = Float64(0)
    for j in range(vocab):
        var e = std_exp(
            Float64(logits.unsafe_offset(j)[].cast[.float64]()) * inv_t
            - row_max
        )
        probs[j] = e
        total += e

    var top_k = vocab if (k <= 0 or k > vocab) else k
    var tau = Float64(0)
    if top_k < vocab or top_p < 1:
        var lo = Float64(0)
        var hi = Float64(1)
        var budget = Float64(top_p) * total
        for _it in range(60):
            var mid = (lo + hi) * 0.5
            var cnt = 0
            var mass = Float64(0)
            for j in range(vocab):
                if probs[j] >= mid:
                    cnt += 1
                    mass += probs[j]
            if cnt <= top_k and mass <= budget:
                hi = mid
            else:
                lo = mid
        tau = hi

    var kept_mass = Float64(0)
    for j in range(vocab):
        if probs[j] >= tau:
            kept_mass += probs[j]
    for j in range(vocab):
        var p = probs[j]
        ref_dist.unsafe_offset(j)[] = Float32(
            p / kept_mass
        ) if p >= tau else Float32(0)


def check_row(
    label: String,
    dist: ImmPointer[Float32, _],
    ref_dist: ImmPointer[Float32, _],
    vocab: Int,
    token: Int,
    seed: UInt64,
    max_kept: Int,
    exact: Bool,
) -> Bool:
    """Checks one returned row against the draw rule and its reference.

    With `exact`, the row keeps exactly the tokens the reference keeps and is
    within `_TV_TOLERANCE` of it. Without, it only keeps at most `max_kept`
    tokens.
    """
    var ok = True
    var total = Float32(0)
    var tv = Float32(0)
    var support_diff = 0
    var kept = 0
    for j in range(vocab):
        var d = dist.unsafe_offset(j)[]
        var r = ref_dist.unsafe_offset(j)[]
        if not (d >= 0):
            print("  ", label, ": dist[", j, "] =", d)
            return False
        total += d
        tv += abs(d - r)
        if d > 0:
            kept += 1
        if (d > 0) != (r > 0):
            support_diff += 1
    tv *= 0.5
    if abs(total - 1) > _SUM_TOLERANCE:
        print("  ", label, ": dist sums to", total)
        ok = False
    if kept > max_kept:
        print("  ", label, ": keeps", kept, "tokens, over", max_kept)
        ok = False
    if exact and tv > _TV_TOLERANCE:
        print("  ", label, ": TV distance to the reference is", tv)
        ok = False
    if exact and support_diff != 0:
        print("  ", label, ":", support_diff, "tokens differ in support")
        ok = False
    return check_draw(label, dist, vocab, token, seed) and ok


def check_draw(
    label: String,
    dist: ImmPointer[Float32, _],
    vocab: Int,
    token: Int,
    seed: UInt64,
) -> Bool:
    """Checks that `token` is where an inverse-CDF walk over `dist` in token
    order stops for the first uniform of `seed`."""
    if token < 0 or token >= vocab or not (dist.unsafe_offset(token)[] > 0):
        print("  ", label, ": token", token, "is outside the kept set")
        return False
    var rng = Random(seed=seed, offset=0)
    var u = rng.step_uniform()[0]
    var before = Float32(0)
    for j in range(token):
        before += dist.unsafe_offset(j)[]
    var through = before + dist.unsafe_offset(token)[]
    if u < before - _CDF_TOLERANCE or u >= through + _CDF_TOLERANCE:
        print(
            "  ",
            label,
            ": token",
            token,
            "covers [",
            before,
            ",",
            through,
            ") but u =",
            u,
        )
        return False
    return True


def fill_random[
    dtype: DType
](logits: MutPointer[Scalar[dtype], _], n: Int, span: Float32, mut rng: Rng,):
    for j in range(n):
        var v = (rng.next_unit() - Float32(0.5)) * span
        logits.unsafe_offset(j)[] = Scalar[dtype](v.cast[dtype]())


def fill_gapped[
    dtype: DType
](logits: MutPointer[Scalar[dtype], _], vocab: Int, mut rng: Rng):
    """Eight high tokens a fixed ratio apart, far above the rest of the row.

    The high tokens sit at multiples of a prime stride, so they land on
    different cores and threads.
    """
    for j in range(vocab):
        var v = rng.next_unit() * Float32(2.0)
        logits.unsafe_offset(j)[] = Scalar[dtype](v.cast[dtype]())
    for h in range(8):
        var v = Float32(10.0) - Float32(0.25) * Float32(h)
        logits.unsafe_offset((h * 131 + 7) % vocab)[] = Scalar[dtype](
            v.cast[dtype]()
        )


def run_case[
    dtype: DType
](
    label: String,
    vocab: Int,
    gapped: Bool,
    k: Int,
    temperature: Float32,
    top_p: Float32,
    exact: Bool = True,
) raises -> Bool:
    """Runs two rows of fresh logits through the kernel and checks both."""
    print("==", label, "==")
    comptime batch = 2
    var logits = List[Scalar[dtype]](length=batch * vocab, fill=0)
    var tokens = List[Int64](length=batch, fill=0)
    var dist = List[Float32](length=batch * vocab, fill=0)
    var ref_dist = List[Float32](length=vocab, fill=0)
    var rng = Rng(s=UInt32(0x2468ACE1))
    for b in range(batch):
        var row = logits.unsafe_ptr().unsafe_offset(b * vocab)
        if gapped:
            fill_gapped[dtype](row, vocab, rng)
        else:
            fill_random[dtype](row, vocab, Float32(6.0), rng)

    comptime first_seed = UInt64(77)
    with DeviceContext.qaic() as ctx:
        run_with_dist[dtype](
            ctx,
            logits.unsafe_ptr(),
            tokens.unsafe_ptr(),
            dist.unsafe_ptr(),
            batch,
            vocab,
            k,
            temperature,
            top_p,
            first_seed,
        )

    var ok = True
    for b in range(batch):
        var row = logits.unsafe_ptr().unsafe_offset(b * vocab)
        host_reference[dtype](
            row,
            ref_dist.unsafe_ptr(),
            vocab,
            k,
            temperature,
            top_p,
        )
        ok = (
            check_row(
                label,
                dist.unsafe_ptr().unsafe_offset(b * vocab),
                ref_dist.unsafe_ptr(),
                vocab,
                Int(tokens[b]),
                first_seed + UInt64(b),
                max_kept=k if k > 0 else vocab,
                exact=exact,
            )
            and ok
        )

    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_greedy[dtype: DType](label: String) raises -> Bool:
    """A temperature of 0 returns the argmax and a one-hot distribution."""
    print("== greedy", label, "==")
    comptime vocab = 4099
    comptime want = 3001
    var logits = List[Scalar[dtype]](length=vocab, fill=0)
    var tokens = List[Int64](length=1, fill=0)
    var dist = List[Float32](length=vocab, fill=0)
    var rng = Rng(s=UInt32(0x5151ABCD))
    fill_random[dtype](logits.unsafe_ptr(), vocab, Float32(16.0), rng)
    logits[want] = Scalar[dtype](20.0)

    with DeviceContext.qaic() as ctx:
        run_with_dist[dtype](
            ctx,
            logits.unsafe_ptr(),
            tokens.unsafe_ptr(),
            dist.unsafe_ptr(),
            batch=1,
            vocab=vocab,
            k=-1,
            temperature=Float32(0),
            top_p=Float32(1),
            first_seed=UInt64(5),
        )

    var ok = Int(tokens[0]) == want
    if not ok:
        print("  token", tokens[0], "is not the argmax", want)
    for j in range(vocab):
        var d = dist[j]
        if j == want:
            if abs(d - 1) > _SUM_TOLERANCE:
                print("  dist[argmax] =", d)
                ok = False
        elif d != 0:
            print("  dist[", j, "] =", d)
            ok = False
            break

    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_row_without_mass() raises -> Bool:
    """A row of -inf logits gets token 0 and zeros, and the row after it is
    unaffected."""
    print("== row without mass ==")
    comptime vocab = 1031
    comptime batch = 2
    var logits = List[Float32](length=batch * vocab, fill=0)
    var tokens = List[Int64](length=batch, fill=0)
    var dist = List[Float32](length=batch * vocab, fill=0)
    var ref_dist = List[Float32](length=vocab, fill=0)
    var rng = Rng(s=UInt32(0x0BADF00D))
    for j in range(vocab):
        logits[j] = neg_inf[DType.float32]()
    fill_random[DType.float32](
        logits.unsafe_ptr().unsafe_offset(vocab), vocab, Float32(6.0), rng
    )

    with DeviceContext.qaic() as ctx:
        run_with_dist[DType.float32](
            ctx,
            logits.unsafe_ptr(),
            tokens.unsafe_ptr(),
            dist.unsafe_ptr(),
            batch,
            vocab,
            k=-1,
            temperature=Float32(1),
            top_p=Float32(1),
            first_seed=UInt64(9),
        )

    var ok = tokens[0] == 0
    if not ok:
        print("  the empty row's token is", tokens[0])
    for j in range(vocab):
        if dist[j] != 0:
            print("  the empty row's dist[", j, "] =", dist[j])
            ok = False
            break
    host_reference[DType.float32](
        logits.unsafe_ptr().unsafe_offset(vocab),
        ref_dist.unsafe_ptr(),
        vocab,
        -1,
        Float32(1),
        Float32(1),
    )
    ok = (
        check_row(
            "live row",
            dist.unsafe_ptr().unsafe_offset(vocab),
            ref_dist.unsafe_ptr(),
            vocab,
            Int(tokens[1]),
            UInt64(10),
            max_kept=vocab,
            exact=True,
        )
        and ok
    )

    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_draw_histogram() raises -> Bool:
    """Rows that differ only in seed get one distribution, and their tokens
    follow it."""
    print("== draw histogram ==")
    comptime vocab = 1031
    comptime batch = 2000
    var logits = List[Float32](length=batch * vocab, fill=0)
    var tokens = List[Int64](length=batch, fill=0)
    var dist = List[Float32](length=batch * vocab, fill=0)
    var rng = Rng(s=UInt32(0x33CC9966))
    fill_gapped[DType.float32](logits.unsafe_ptr(), vocab, rng)
    for b in range(1, batch):
        for j in range(vocab):
            logits[b * vocab + j] = logits[j]

    with DeviceContext.qaic() as ctx:
        run_with_dist[DType.float32](
            ctx,
            logits.unsafe_ptr(),
            tokens.unsafe_ptr(),
            dist.unsafe_ptr(),
            batch,
            vocab,
            k=8,
            temperature=Float32(1),
            top_p=Float32(1),
            first_seed=UInt64(0),
        )

    var ok = True
    var hist = List[Int](length=vocab, fill=0)
    for b in range(batch):
        for j in range(vocab):
            if dist[b * vocab + j] != dist[j]:
                print("  row", b, "differs from row 0 at token", j)
                ok = False
                break
        var token = Int(tokens[b])
        if check_draw(
            "histogram row",
            dist.unsafe_ptr().unsafe_offset(b * vocab),
            vocab,
            token,
            UInt64(b),
        ):
            hist[token] += 1
        else:
            ok = False
        if not ok:
            break

    var tv = Float32(0)
    for j in range(vocab):
        tv += abs(Float32(hist[j]) / Float32(batch) - dist[j])
    tv *= 0.5
    # Eight kept tokens and 2000 draws put the sampling noise near 0.02.
    if tv > 0.05:
        print("  TV distance of the histogram is", tv)
        ok = False

    print("  ->", "PASS" if ok else "FAIL")
    return ok


def main() raises:
    var results = [
        run_case[DType.float32](
            "unfiltered f32",
            1031,
            gapped=False,
            k=-1,
            temperature=Float32(0.7),
            top_p=Float32(1),
        ),
        run_case[DType.float16](
            "unfiltered f16",
            1031,
            gapped=False,
            k=-1,
            temperature=Float32(0.7),
            top_p=Float32(1),
        ),
        # The production vocabulary plus a scalar tail on some threads.
        run_case[DType.float16](
            "unfiltered f16 large",
            262149,
            gapped=False,
            k=-1,
            temperature=Float32(1),
            top_p=Float32(1),
        ),
        run_case[DType.float32](
            "top-k f32",
            1031,
            gapped=True,
            k=5,
            temperature=Float32(1),
            top_p=Float32(1),
        ),
        run_case[DType.float16](
            "top-k f16",
            1031,
            gapped=True,
            k=5,
            temperature=Float32(1),
            top_p=Float32(1),
        ),
        # The three highest tokens hold 0.59 of the mass and the four
        # highest 0.70.
        run_case[DType.float32](
            "top-p f32",
            1031,
            gapped=True,
            k=-1,
            temperature=Float32(1),
            top_p=Float32(0.65),
        ),
        run_case[DType.float32](
            "top-k and top-p f32",
            1031,
            gapped=True,
            k=2,
            temperature=Float32(1),
            top_p=Float32(0.65),
        ),
        # Random logits have no gap at the cutoff, so the kept set can differ
        # from the reference by the tokens nearest to it. This case checks
        # the row against itself only.
        run_case[DType.float16](
            "top-k and top-p f16 large",
            262144,
            gapped=False,
            k=64,
            temperature=Float32(0.25),
            top_p=Float32(0.95),
            exact=False,
        ),
        test_greedy[DType.float32]("f32"),
        test_greedy[DType.float16]("f16"),
        test_row_without_mass(),
        test_draw_histogram(),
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
