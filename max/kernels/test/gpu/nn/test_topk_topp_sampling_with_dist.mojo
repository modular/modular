# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Tests `topk_topp_sampling_from_prob`'s `emit_dist` output.

With `emit_dist`, the sampler also writes the masked renormalized
distribution it drew from. Speculative decoding subtracts that distribution
to build its rejection residual, and reads the sampled token's probability
out of it.

The reference evaluates the accept predicate directly: a token survives iff
`count(e > e_tok) < k` and `mass(e > e_tok) <= top_p * total`. That is O(d^2),
so the exact cases stay at moderate widths.
"""

from std.math import exp, gcd, sqrt
from std.random import Random
from std.utils.numerics import inf, isfinite, nan, neg_inf
from max.gpu.host import DeviceContext, HostBuffer
from layout import TileTensor, row_major
from std.testing import assert_almost_equal, assert_equal, assert_true

from nn.sampling import topk_topp_sampling_from_prob
from nn.sampling.topk_fi import (
    topk_topp_sampling_from_prob as single_block_sampling_from_prob,
)


def scrambled_logit(row: Int, col: Int) -> Float64:
    """A deterministic, non-monotonic fill spanning a few logit decades."""
    var h = (col * 2654435761 + row * 97) % 1_000_003
    return Float64(h) / 1_000_003.0 * 12.0 - 6.0


def steep_head_logit(row: Int, col: Int) -> Float64:
    """`scrambled_logit` with 64 scattered columns lifted above it.

    The head values step down by 0.125, which is at least one bf16 spacing
    below 16, so each is a distinct bfloat16 and the row has a strict top-k
    and top-p ordering. On `scrambled_logit` alone, 200k columns share only
    a few hundred bfloat16 buckets near the max, so every cutoff would land
    on one tied plateau.
    """
    var off = col - 5 - 11 * row
    if off >= 0 and off % 3001 == 0 and off // 3001 < 64:
        return 15.5 - 0.125 * Float64(off // 3001)
    return scrambled_logit(row, col)


def head_col(row: Int, i: Int) -> Int:
    """Returns the column of head value `i` (the `i`-th largest) in `row`."""
    return 5 + 11 * row + 3001 * i


def bf16_weight(
    row: Int, col: Int, row_max: Float64, temperature: Float64
) -> Float64:
    """Returns the unnormalized softmax weight of `steep_head_logit` in bf16."""
    return exp(
        (Float64(steep_head_logit(row, col).cast[DType.bfloat16]()) - row_max)
        / temperature
    )


def reference_masked_probs(
    logits: List[Float64],
    k: Int,
    top_p: Float64,
    temperature: Float64,
    min_p: Float64 = 0.0,
) -> List[Float64]:
    """Masked, renormalized reference distribution, O(d^2)."""
    var d = len(logits)
    var row_max = logits[0]
    for i in range(1, d):
        row_max = max(row_max, logits[i])

    var inv_temp = 1.0 / max(temperature, 1e-6)
    var e = List[Float64]()
    var total = 0.0
    for i in range(d):
        var v = exp((logits[i] - row_max) * inv_temp)
        e.append(v)
        total += v

    var k_eff = d if (k <= 0 or k > d) else k
    # The top-p budget scales with the unmasked mass; only the working
    # weights below take the min-p mask, matching the kernel.
    var p_eff = top_p.clamp(0.0, 1.0) * total
    if min_p > 0:
        for i in range(d):
            if e[i] < min_p:
                e[i] = 0.0

    # The largest weight that fails the predicate is the cutoff; every token
    # strictly above it survives.
    var cutoff = 0.0
    for i in range(d):
        var count_above = 0
        var mass_above = 0.0
        for j in range(d):
            if e[j] > e[i]:
                count_above += 1
                mass_above += e[j]
        if count_above >= k_eff or mass_above > p_eff:
            cutoff = max(cutoff, e[i])

    var kept_mass = 0.0
    for i in range(d):
        if e[i] > cutoff:
            kept_mass += e[i]

    var probs = List[Float64]()
    for i in range(d):
        probs.append(e[i] / kept_mass if e[i] > cutoff else 0.0)
    return probs^


struct SamplingRun(Movable):
    var tokens: List[Int]
    var dist: List[Float64]

    def __init__(out self, var tokens: List[Int], var dist: List[Float64]):
        self.tokens = tokens^
        self.dist = dist^


def run_sampling[
    dtype: DType = .float32, emit_dist: Bool = True
](
    ctx: DeviceContext,
    logits_host: HostBuffer[dtype],
    rows: Int,
    d: Int,
    *,
    k: Int,
    top_p: Float64,
    temperature: Float64,
    seed_base: UInt64,
    min_p: Float64 = 0.0,
    pass_min_p: Bool = True,
    single_block: Bool = False,
    pool_pad: Optional[Int] = None,
) raises -> SamplingRun:
    """Runs one launch and returns its tokens and distributions.

    With `pool_pad`, the distributions go to a pool of -1 instead, its rows
    that many columns wider than `d`: row `r` names pool row `rows - r`, and
    no row names row 0.
    """
    var logits_dev = ctx.enqueue_create_buffer[dtype](rows * d)
    ctx.enqueue_copy(logits_dev, logits_host)

    var tokens_dev = ctx.enqueue_create_buffer[.int64](rows)
    var dist_layout = row_major(rows, d) if emit_dist else row_major(1, 1)
    if case .some(pad) = pool_pad:
        dist_layout = row_major(rows + 1, d + pad)
    var dist_len = Int(dist_layout.shape_coord().product())
    var dist_dev = ctx.enqueue_create_buffer[.float32](dist_len)
    dist_dev.enqueue_fill(-1)

    var temp_host = ctx.enqueue_create_host_buffer[.float32](rows)
    var top_p_host = ctx.enqueue_create_host_buffer[.float32](rows)
    var top_k_host = ctx.enqueue_create_host_buffer[.int64](rows)
    var seed_host = ctx.enqueue_create_host_buffer[.uint64](rows)
    var min_p_host = ctx.enqueue_create_host_buffer[.float32](rows)
    var dist_rows_host = ctx.enqueue_create_host_buffer[.int64](rows)
    for row in range(rows):
        temp_host[row] = Float32(temperature)
        top_p_host[row] = Float32(top_p)
        top_k_host[row] = Int64(k)
        seed_host[row] = seed_base + UInt64(row)
        min_p_host[row] = Float32(min_p)
        dist_rows_host[row] = Int64(rows - row)
    var temp_dev = ctx.enqueue_create_buffer[.float32](rows)
    var top_p_dev = ctx.enqueue_create_buffer[.float32](rows)
    var top_k_dev = ctx.enqueue_create_buffer[.int64](rows)
    var seed_dev = ctx.enqueue_create_buffer[.uint64](rows)
    var min_p_dev = ctx.enqueue_create_buffer[.float32](rows)
    var dist_rows_dev = ctx.enqueue_create_buffer[.int64](rows)
    ctx.enqueue_copy(temp_dev, temp_host)
    ctx.enqueue_copy(top_p_dev, top_p_host)
    ctx.enqueue_copy(top_k_dev, top_k_host)
    ctx.enqueue_copy(seed_dev, seed_host)
    ctx.enqueue_copy(min_p_dev, min_p_host)
    ctx.enqueue_copy(dist_rows_dev, dist_rows_host)

    # `sampler.fused_token_sampling_with_dist` omits the min-p array.
    # Exercise that calling convention as well as explicit per-row thresholds.
    var min_p_t = (
        TileTensor(min_p_dev, row_major(rows)).as_unsafe_any_origin().as_imm()
    )
    var min_p_arg = Optional(min_p_t)
    if not pass_min_p:
        min_p_arg = None
    var dist_rows_arg = Optional(
        TileTensor(dist_rows_dev, row_major(rows)).as_imm()
    )
    if not pool_pad:
        dist_rows_arg = None

    # `d` is the top_k default, so a per-row -1 means keep every token. The
    # single-block entry is reachable through the dispatcher only past the
    # shared-memory gate, where the O(d^2) reference is unusable, so exact
    # cases call it directly.
    if single_block:
        single_block_sampling_from_prob[
            from_logits=True, emit_dist=emit_dist, dist_dtype=DType.float32
        ](
            ctx,
            TileTensor(logits_dev, row_major(rows, d)),
            TileTensor(tokens_dev, row_major(rows)),
            d,
            rng_seed=TileTensor(seed_dev, row_major(rows))
            .as_unsafe_any_origin()
            .as_imm(),
            top_k_arr=TileTensor(top_k_dev, row_major(rows))
            .as_unsafe_any_origin()
            .as_imm(),
            top_p_arr=TileTensor(top_p_dev, row_major(rows))
            .as_unsafe_any_origin()
            .as_imm(),
            temperature=TileTensor(temp_dev, row_major(rows))
            .as_unsafe_any_origin()
            .as_imm(),
            min_p=min_p_arg,
            out_dist=TileTensor(dist_dev, dist_layout).as_unsafe_any_origin(),
            dist_rows=dist_rows_arg,
        )
    else:
        topk_topp_sampling_from_prob[
            from_logits=True, emit_dist=emit_dist, dist_dtype=DType.float32
        ](
            ctx,
            TileTensor(logits_dev, row_major(rows, d)),
            TileTensor(tokens_dev, row_major(rows)),
            d,
            rng_seed=TileTensor(seed_dev, row_major(rows))
            .as_unsafe_any_origin()
            .as_imm(),
            top_k_arr=TileTensor(top_k_dev, row_major(rows))
            .as_unsafe_any_origin()
            .as_imm(),
            top_p_arr=TileTensor(top_p_dev, row_major(rows))
            .as_unsafe_any_origin()
            .as_imm(),
            temperature=TileTensor(temp_dev, row_major(rows))
            .as_unsafe_any_origin()
            .as_imm(),
            min_p=min_p_arg,
            out_dist=TileTensor(dist_dev, dist_layout).as_unsafe_any_origin(),
            dist_rows=dist_rows_arg,
        )

    var tokens_out = ctx.enqueue_create_host_buffer[.int64](rows)
    var dist_out = ctx.enqueue_create_host_buffer[.float32](dist_len)
    ctx.enqueue_copy(tokens_out, tokens_dev)
    ctx.enqueue_copy(dist_out, dist_dev)
    ctx.synchronize()

    var tokens = List[Int]()
    for row in range(rows):
        tokens.append(Int(tokens_out[row]))
    var dist = List[Float64]()
    for i in range(dist_len):
        dist.append(Float64(dist_out[i]))

    _ = logits_dev^
    _ = tokens_dev^
    _ = dist_dev^
    _ = temp_dev^
    _ = top_p_dev^
    _ = top_k_dev^
    _ = seed_dev^
    _ = min_p_dev^
    _ = dist_rows_dev^

    return SamplingRun(tokens^, dist^)


def fill_logits[
    dtype: DType
](ctx: DeviceContext, rows: Int, d: Int) raises -> HostBuffer[dtype]:
    var host = ctx.enqueue_create_host_buffer[dtype](rows * d)
    for row in range(rows):
        for col in range(d):
            host[row * d + col] = scrambled_logit(row, col).cast[dtype]()
    return host^


def test_dist_matches_reference[
    dtype: DType = .float32
](
    ctx: DeviceContext,
    rows: Int,
    d: Int,
    *,
    k: Int,
    top_p: Float64,
    temperature: Float64,
    min_p: Float64 = 0.0,
    pass_min_p: Bool = True,
    single_block: Bool = False,
) raises:
    """The emitted distribution equals the reference masked softmax.

    The sampled token must also carry positive mass in it -- that is the
    invariant speculative decoding relies on to read `q` back out.
    """
    var logits_host = fill_logits[dtype](ctx, rows, d)
    var run = run_sampling[dtype](
        ctx,
        logits_host,
        rows,
        d,
        k=k,
        top_p=top_p,
        temperature=temperature,
        seed_base=1234,
        min_p=min_p,
        pass_min_p=pass_min_p,
        single_block=single_block,
    )

    for row in range(rows):
        var logits = List[Float64]()
        for col in range(d):
            logits.append(Float64(logits_host[row * d + col]))
        var expected = reference_masked_probs(
            logits, k, top_p, temperature, min_p
        )

        var dist_sum = 0.0
        for col in range(d):
            var got = run.dist[row * d + col]
            dist_sum += got
            assert_almost_equal(
                got,
                expected[col],
                rtol=1e-3,
                atol=1e-9,
                msg=String(t"row={row} d={d} col={col}: dist mismatch"),
            )
        assert_almost_equal(
            dist_sum,
            1.0,
            rtol=1e-3,
            msg=String(t"row={row} d={d}: dist must sum to 1"),
        )
        assert_true(
            run.dist[row * d + run.tokens[row]] > 0.0,
            msg=String(
                t"row={row} d={d}: sampled token {run.tokens[row]} has no"
                t" mass in the emitted distribution"
            ),
        )


def test_dist_rows_write_their_pool_rows(
    ctx: DeviceContext,
    rows: Int,
    d: Int,
    *,
    pad: Int,
    single_block: Bool = False,
) raises:
    """With `dist_rows`, each row's distribution goes to the pool row it
    names, and only to its first `d` columns.

    The tokens match a dense run's, and so do the values: exactly when the
    row stride keeps the dense run's vector width, and to rounding when a
    narrower vector reorders the row sums.
    """
    var logits_host = fill_logits[.float32](ctx, rows, d)

    def run(pool_pad: Optional[Int]) raises {imm} -> SamplingRun:
        return run_sampling(
            ctx,
            logits_host,
            rows,
            d,
            k=40,
            top_p=0.9,
            temperature=0.7,
            seed_base=77,
            pass_min_p=False,
            single_block=single_block,
            pool_pad=pool_pad,
        )

    var dense = run(None)
    var pooled = run(pad)

    var width = d + pad
    for col in range(width):
        assert_equal(pooled.dist[col], -1.0, msg="the unnamed pool row is kept")
    for row in range(rows):
        assert_equal(
            pooled.tokens[row],
            dense.tokens[row],
            msg=String(t"row={row} d={d}: token differs from the dense run"),
        )
        for col in range(width):
            var got = pooled.dist[(rows - row) * width + col]
            var msg = String(t"row={row} d={d} col={col}: pooled dist")
            if col >= d:
                assert_equal(got, -1.0, msg=msg)
            elif gcd(8, width) == gcd(8, d):
                assert_equal(got, dense.dist[row * d + col], msg=msg)
            else:
                assert_almost_equal(
                    got, dense.dist[row * d + col], rtol=1e-5, msg=msg
                )


def test_degenerate_rows_emit_zero_dist[
    dtype: DType = .float32
](ctx: DeviceContext, *, single_block: Bool = False) raises:
    """A row with no usable distribution emits zeros, never NaN.

    Speculative decoding reads `q == 0` as "no distribution for this row" and
    never divides by it, so a NaN row poisons its rejection residual instead.
    Two shapes reach that contract: a row whose own max is non-finite (`+Inf`
    or all-NaN -- every weight goes NaN, so nothing ever accepts) and, the
    shape the kernel fuzzer found, a row holding a lone NaN. The row max
    ignores a NaN logit, so only that weight goes NaN: the rest of the row
    still accepts its draw and the row's total mass is NaN.
    """
    comptime rows = 4
    comptime d = 64
    comptime live_row = 3
    var logits_host = ctx.enqueue_create_host_buffer[dtype](rows * d)
    for row in range(rows):
        for col in range(d):
            logits_host[row * d + col] = scrambled_logit(row, col).cast[dtype]()
    # Row 0: a lone NaN (finite max, NaN total mass).
    logits_host[d // 2] = nan[dtype]()
    # Row 1: all `-Inf` (every weight zero).
    for col in range(d):
        logits_host[1 * d + col] = neg_inf[dtype]()
    # Row 2: a single `+Inf` (the row max goes `+Inf`: every weight NaN).
    logits_host[2 * d + 3] = inf[dtype]()

    var run = run_sampling[dtype](
        ctx,
        logits_host,
        rows,
        d,
        k=0,
        top_p=1.0,
        temperature=1.0,
        seed_base=7,
        single_block=single_block,
    )

    for row in range(live_row):
        for col in range(d):
            assert_equal(
                run.dist[row * d + col],
                0.0,
                msg=String(
                    t"row={row} col={col}: a row with no distribution must"
                    t" emit zeros"
                ),
            )
        assert_true(
            run.tokens[row] >= 0 and run.tokens[row] < d,
            msg=String(t"row={row}: token {run.tokens[row]} is out of range"),
        )

    # The live row is untouched: the kernel still emits a full distribution.
    var dist_sum = 0.0
    for col in range(d):
        var got = run.dist[live_row * d + col]
        assert_true(
            isfinite(got),
            msg=String(t"live row col={col}: non-finite probability"),
        )
        dist_sum += got
    assert_almost_equal(
        dist_sum,
        1.0,
        rtol=1e-3,
        msg=String("live row: dist must sum to 1"),
    )


def test_token_in_its_distribution(
    ctx: DeviceContext, rows: Int, d: Int, *, k: Int, top_p: Float64
) raises:
    """Each drawn token carries mass in the distribution emitted with it, and
    the same seeds draw the same tokens again.

    Speculative decoding reads the drafted token's probability back out of
    that distribution, so a token outside it would be a draft the verifier
    can only reject.
    """
    var logits_host = fill_logits[.float32](ctx, rows, d)
    var first = run_sampling[.float32, emit_dist=True](
        ctx,
        logits_host,
        rows,
        d,
        k=k,
        top_p=top_p,
        temperature=1.0,
        seed_base=99,
    )
    var again = run_sampling[.float32, emit_dist=True](
        ctx,
        logits_host,
        rows,
        d,
        k=k,
        top_p=top_p,
        temperature=1.0,
        seed_base=99,
    )
    for row in range(rows):
        var token = first.tokens[row]
        assert_true(
            first.dist[row * d + token] > 0,
            String(t"row={row}: token {token} has no mass in its distribution"),
        )
        assert_equal(
            token,
            again.tokens[row],
            msg=String(t"row={row}: the same seed drew a different token"),
        )


def test_last_quantile_draws_a_token(ctx: DeviceContext, d: Int) raises:
    """A uniform at the top of its range still draws a token with mass.

    The row is one likely token, a flat tail, and a last column without mass,
    as in a padded vocabulary. Every order of adding it up rounds differently,
    by more than this uniform is away from one. A draw scaled by one sum but
    searched for in another then lands past the end of the row.
    """
    comptime top_of_range = Float32(1 - 2.0**-23)
    var seed = UInt64(0)
    var uniform = Float32(0)
    while uniform < top_of_range:
        seed += 1
        var generator = Random(seed=seed)
        uniform = generator.step_uniform()[0]

    var logits = ctx.enqueue_create_host_buffer[.float32](d)
    for col in range(d):
        logits[col] = -16.7
    logits[0] = 0
    logits[d - 1] = -60
    var run = run_sampling(
        ctx,
        logits,
        1,
        d,
        k=-1,
        top_p=1.0,
        temperature=1.0,
        seed_base=seed,
        pass_min_p=False,
    )
    assert_true(
        run.tokens[0] < d - 1,
        msg=String(t"d={d} seed={seed}: drew the last column"),
    )


def test_empirical_distribution[
    emit_dist: Bool = True
](
    ctx: DeviceContext,
    rows: Int,
    d: Int,
    *,
    k: Int,
    top_p: Float64,
    min_p: Float64 = 0.0,
) raises:
    """Token frequencies over independently seeded rows match the reference.

    Every row carries the same logits, so one launch yields `rows` draws from
    the same distribution.
    """
    var logits_host = ctx.enqueue_create_host_buffer[.float32](rows * d)
    for row in range(rows):
        for col in range(d):
            logits_host[row * d + col] = Float32(scrambled_logit(0, col))

    var run = run_sampling[.float32, emit_dist=emit_dist](
        ctx,
        logits_host,
        rows,
        d,
        k=k,
        top_p=top_p,
        temperature=1.0,
        seed_base=7000,
        min_p=min_p,
    )

    var logits = List[Float64]()
    for col in range(d):
        logits.append(scrambled_logit(0, col))
    var expected = reference_masked_probs(logits, k, top_p, 1.0, min_p)

    var counts = List[Int](length=d, fill=0)
    for row in range(rows):
        counts[run.tokens[row]] += 1

    # Each token's count is Binomial(rows, p); 5 sigma keeps the test stable
    # while still catching a wrong distribution.
    for col in range(d):
        var p = expected[col]
        var observed = Float64(counts[col])
        var mean = p * Float64(rows)
        var sigma = sqrt(mean * (1.0 - p)) + 1.0
        assert_true(
            abs(observed - mean) <= 5.0 * sigma,
            msg=String(
                t"token {col}: observed {observed} vs expected {mean}"
                t" (p={p}, rows={rows})"
            ),
        )
        if p == 0.0:
            assert_equal(
                counts[col],
                0,
                msg=String(t"token {col} is masked out but was sampled"),
            )


def test_empirical_distribution_cluster(
    ctx: DeviceContext,
    *,
    launches: Int,
    rows: Int,
    d: Int,
    k: Int,
    top_p: Float64,
    min_p: Float64 = 0.0,
) raises:
    """`test_empirical_distribution` for the cluster kernel.

    That test needs thousands of draws, but a batch that large takes the
    single-block kernel. Here the batch stays small enough to cluster and the
    draws accumulate over many launches, re-seeded per launch.
    """
    var logits_host = ctx.enqueue_create_host_buffer[.float32](rows * d)
    for row in range(rows):
        for col in range(d):
            logits_host[row * d + col] = Float32(scrambled_logit(0, col))

    var counts = List[Int](length=d, fill=0)
    for launch in range(launches):
        var run = run_sampling[.float32](
            ctx,
            logits_host,
            rows,
            d,
            k=k,
            top_p=top_p,
            temperature=1.0,
            seed_base=9000 + UInt64(launch * rows),
            min_p=min_p,
        )
        for row in range(rows):
            counts[run.tokens[row]] += 1

    var logits = List[Float64]()
    for col in range(d):
        logits.append(scrambled_logit(0, col))
    var expected = reference_masked_probs(logits, k, top_p, 1.0, min_p)

    var n = launches * rows
    for col in range(d):
        var p = expected[col]
        var observed = Float64(counts[col])
        var mean = p * Float64(n)
        var sigma = sqrt(mean * (1.0 - p)) + 1.0
        assert_true(
            abs(observed - mean) <= 5.0 * sigma,
            msg=String(
                t"token {col}: observed {observed} vs expected {mean}"
                t" (p={p}, n={n})"
            ),
        )
        if p == 0.0:
            assert_equal(
                counts[col],
                0,
                msg=String(t"token {col} is masked out but was sampled"),
            )


def test_bf16_top_k_ties(ctx: DeviceContext) raises:
    """Moving a tied cutoff across zero preserves seeded draws."""
    comptime rows = 16
    comptime d = 512
    # Each row holds the maxima, then the logits that tie for the last top-k
    # slot, then a tail with enough mass to force retries for most seeds.
    comptime maxima = 39
    comptime tie_end = maxima + 4
    comptime tied_k = maxima + 1

    def sample(
        ctx: DeviceContext,
        shift: Float32,
        k: Int,
        head: Float32 = 0.125,
        top_p: Float64 = 1.0,
    ) raises -> SamplingRun:
        var logits = ctx.enqueue_create_host_buffer[.bfloat16](rows * d)
        for row in range(rows):
            for col in range(d):
                var value = Float32(-0.5)
                if col < maxima:
                    value = head
                elif col < tie_end:
                    value = 0
                logits[row * d + col] = (value + shift).cast[.bfloat16]()
        return run_sampling[.bfloat16](
            ctx,
            logits,
            rows,
            d,
            k=k,
            top_p=top_p,
            temperature=1.0,
            seed_base=1234,
            pass_min_p=False,
        )

    # All shifts are exact in BF16. Exercise the gap around zero, the
    # first exact negative bin, and a row with a negative maximum.
    var positive = sample(ctx, 8.0, tied_k)
    for shift in [-0.0625, -0.125, -0.25, -2.0]:
        var shifted = sample(ctx, Float32(shift), tied_k)
        assert_equal(positive.tokens, shifted.tokens)
        assert_equal(positive.dist, shifted.dist)

    for row in range(rows):
        assert_true(positive.tokens[row] < tie_end)
        var total = Float64(0)
        for col in range(d):
            var idx = row * d + col
            assert_equal(positive.dist[idx] > 0, col < tie_end)
            total += positive.dist[idx]
        assert_almost_equal(total, 1.0, rtol=1e-6)

    # The maxima carry just under half the mass. Both limits must include
    # the tied logits at -1, just past the gap.
    var top_k = sample(ctx, -1.0, tied_k, head=2.0)
    var top_p = sample(ctx, -1.0, -1, head=2.0, top_p=0.502)
    assert_equal(top_k.tokens, top_p.tokens)
    assert_equal(top_k.dist, top_p.dist)
    assert_true(top_k.dist[tie_end - 1] > 0)
    assert_equal(top_k.dist[tie_end], 0.0)

    # The first tail logit ties with the entire tail. Both draws must keep
    # the same tokens and map each seed to the same first CDF crossing.
    var tied = sample(ctx, 8.0, tie_end + 1)
    var unrestricted = sample(ctx, 8.0, -1)
    for row in range(rows):
        assert_equal(unrestricted.tokens[row], tied.tokens[row])
        for col in range(d):
            var idx = row * d + col
            assert_almost_equal(
                unrestricted.dist[idx], tied.dist[idx], rtol=1e-6
            )


def test_bf16_matches_fp32(
    ctx: DeviceContext, rows: Int, d: Int, *, pad: Int
) raises:
    """BF16 logits give the same draws as the same values in FP32.

    Only a BF16 launch can take its cutoff from the logit histogram. An FP32
    launch always searches for it, so the tokens and the distributions must
    agree bit for bit. They go to a pool `pad` columns wider than `d`.
    """
    var bf16 = fill_logits[.bfloat16](ctx, rows, d)
    var fp32 = ctx.enqueue_create_host_buffer[.float32](rows * d)
    for i in range(rows * d):
        fp32[i] = bf16[i].cast[.float32]()

    # The logits are uniform in [-6, 6]. By rank and then by mass, the cutoff
    # falls in the positive bins, the gap around zero and the negative bins.
    # The last two budgets are below the weight of one maximum, so only the
    # tied maxima stay.
    var limits: List[Tuple[Int, Float64]] = [
        (d // 10, 1.0),
        (d // 2, 1.0),
        (3 * d // 4, 1.0),
        (-1, 0.9),
        (-1, 0.9975),
        (-1, 0.9999),
        (-1, 0.0),
        (-1, 1e-4),
    ]
    for k, top_p in limits:

        def run[
            dtype: DType
        ](logits: HostBuffer[dtype]) raises {imm} -> SamplingRun:
            return run_sampling(
                ctx,
                logits,
                rows,
                d,
                k=k,
                top_p=top_p,
                temperature=1.0,
                seed_base=55,
                pass_min_p=False,
                pool_pad=pad,
            )

        var counted = run(bf16)
        var searched = run(fp32)
        var msg = String(t"d={d} k={k} top_p={top_p}")
        assert_equal(counted.tokens, searched.tokens, msg=msg)
        var differing = 0
        for i in range(len(counted.dist)):
            if counted.dist[i] != searched.dist[i]:
                differing += 1
        assert_equal(differing, 0, msg=msg)


def test_partial_neg_inf_tail(
    ctx: DeviceContext,
    rows: Int,
    d: Int,
    unpadded: Int,
    *,
    k: Int,
    top_p: Float64,
    temperature: Float64,
) raises:
    """Columns `unpadded..d` at `-inf` get zero mass and are never drawn.

    This is the padded-vocabulary shape of Inkling 2's sampled drafts: the
    head keeps the target's padded width and masks the tail. The same seeds
    on the logits sliced to `unpadded` columns must give the same
    distribution on the trained columns. The tokens are not compared: the two
    widths split the row differently across the cluster, so a draw need not
    land on the same column.

    The logits are bfloat16, as the draft's head emits them. A restricting
    top-k or top-p must keep exactly the head columns the definition keeps,
    which `steep_head_logit` makes strictly ordered.
    """
    comptime dtype = DType.bfloat16
    var padded = ctx.enqueue_create_host_buffer[dtype](rows * d)
    var sliced = ctx.enqueue_create_host_buffer[dtype](rows * unpadded)
    for row in range(rows):
        for col in range(d):
            if col < unpadded:
                var v = steep_head_logit(row, col).cast[dtype]()
                padded[row * d + col] = v
                sliced[row * unpadded + col] = v
            else:
                padded[row * d + col] = neg_inf[dtype]()

    # The unfiltered fast path takes a null min-p array, as the graph op does.
    var run = run_sampling[dtype](
        ctx,
        padded,
        rows,
        d,
        k=k,
        top_p=top_p,
        temperature=temperature,
        seed_base=4321,
        pass_min_p=False,
    )
    var ref_run = run_sampling[dtype](
        ctx,
        sliced,
        rows,
        unpadded,
        k=k,
        top_p=top_p,
        temperature=temperature,
        seed_base=4321,
        pass_min_p=False,
    )

    for row in range(rows):
        var token = run.tokens[row]
        assert_true(
            token >= 0 and token < unpadded,
            msg=String(t"row={row}: drew column {token} of the -inf tail"),
        )
        assert_true(
            run.dist[row * d + token] > 0.0,
            msg=String(t"row={row}: token {token} has no mass"),
        )
        var head_sum = 0.0
        for col in range(unpadded):
            var got = run.dist[row * d + col]
            head_sum += got
            assert_almost_equal(
                got,
                ref_run.dist[row * unpadded + col],
                rtol=1e-3,
                atol=1e-9,
                msg=String(t"row={row} col={col}: differs from sliced run"),
            )
        assert_almost_equal(
            head_sum,
            1.0,
            rtol=1e-3,
            msg=String(t"row={row}: trained columns must sum to 1"),
        )
        for col in range(unpadded, d):
            assert_equal(
                run.dist[row * d + col],
                0.0,
                msg=String(t"row={row} col={col}: -inf tail has mass"),
            )

        var row_max = steep_head_logit(row, 0)
        for col in range(1, unpadded):
            row_max = max(row_max, steep_head_logit(row, col))
        var total = 0.0
        for col in range(unpadded):
            total += bf16_weight(row, col, row_max, temperature)

        # A restricting cutoff must keep the smallest top-k / top-p prefix of
        # the 64 distinct head columns, counted from the unmasked softmax.
        if k > 0 or top_p < 1.0:
            var expected_kept = 0
            var mass = 0.0
            var mass_before_last = 0.0
            while expected_kept < 64 and mass < top_p:
                mass_before_last = mass
                mass += (
                    bf16_weight(
                        row, head_col(row, expected_kept), row_max, temperature
                    )
                    / total
                )
                expected_kept += 1
                if k > 0 and expected_kept == k:
                    break
            assert_true(
                expected_kept > 1 and expected_kept < 64,
                msg=String(
                    t"row={row}: cutoff {expected_kept} is not interior"
                ),
            )
            # Exactly head columns 0..expected_kept-1 keep mass.
            var keep = List[Bool](length=unpadded, fill=False)
            for i in range(expected_kept):
                keep[head_col(row, i)] = True
            for col in range(unpadded):
                assert_equal(
                    run.dist[row * d + col] > 0.0,
                    keep[col],
                    msg=String(t"row={row} col={col}: wrong kept set"),
                )
            assert_true(
                k > 0 or (mass >= top_p and mass_before_last < top_p),
                msg=String(
                    t"row={row}: kept mass {mass} / {mass_before_last} does"
                    t" not straddle top_p={top_p}"
                ),
            )

        # Without top-k and top-p the sliced run is a plain softmax, which an
        # O(d) loop checks independently of the kernel.
        if k <= 0 and top_p >= 1.0:
            for col in range(unpadded):
                var expected = (
                    bf16_weight(row, col, row_max, temperature) / total
                )
                assert_almost_equal(
                    run.dist[row * d + col],
                    expected,
                    rtol=2e-3,
                    atol=1e-9,
                    msg=String(t"row={row} col={col}: not the softmax"),
                )


def main() raises:
    with DeviceContext() as ctx:
        test_dist_matches_reference(
            ctx, rows=4, d=1024, k=-1, top_p=1.0, temperature=1.0
        )
        test_dist_matches_reference(
            ctx, rows=4, d=257, k=8, top_p=1.0, temperature=1.0
        )
        test_dist_matches_reference(
            ctx, rows=4, d=1024, k=-1, top_p=0.9, temperature=1.0
        )
        test_dist_matches_reference(
            ctx, rows=2, d=16384, k=-1, top_p=0.9, temperature=1.0
        )
        test_dist_matches_reference(
            ctx, rows=4, d=1024, k=64, top_p=0.8, temperature=0.7
        )
        # Greedy rows: temperature 0 is clamped and collapses to the argmax.
        test_dist_matches_reference(
            ctx, rows=2, d=256, k=-1, top_p=1.0, temperature=0.0
        )
        test_dist_matches_reference[.bfloat16](
            ctx, rows=2, d=512, k=32, top_p=0.95, temperature=1.0
        )
        test_dist_matches_reference[.bfloat16](
            ctx, rows=2, d=257, k=40, top_p=1.0, temperature=0.7
        )
        test_dist_matches_reference[.bfloat16](
            ctx, rows=2, d=512, k=256, top_p=0.8, temperature=1.0
        )
        test_dist_matches_reference[.bfloat16](
            ctx, rows=2, d=128, k=10, top_p=0.7, temperature=0.0
        )
        test_bf16_top_k_ties(ctx)
        # The odd stride narrows the vectors to one element.
        test_bf16_matches_fp32(ctx, rows=4, d=1000, pad=3)
        # Two CTAs share each row, so they merge their histograms.
        test_bf16_matches_fp32(ctx, rows=2, d=98304, pad=8)
        # A batch wider than the SM count: the grid runs multiple waves of
        # clusters.
        test_dist_matches_reference(
            ctx, rows=160, d=512, k=16, top_p=0.9, temperature=1.0
        )
        # A vocabulary whose per-CTA slice does not fit the shared-memory
        # budget: the launcher falls back to the single-block kernel and its
        # emit_dist tail, which are otherwise unexercised on cluster devices.
        test_token_in_its_distribution(ctx, rows=2, d=249856, k=40, top_p=0.95)
        # Exercise two- and four-block row groups.
        test_token_in_its_distribution(ctx, rows=100, d=16384, k=40, top_p=0.95)
        test_token_in_its_distribution(ctx, rows=50, d=32768, k=40, top_p=0.95)
        # Vocabularies narrower than one block: under a cluster most CTAs own
        # no elements and contribute only reduction identities -- the shape
        # the rejection sampler reaches with its unit-test vocabularies.
        test_dist_matches_reference(
            ctx, rows=4, d=6, k=-1, top_p=0.6, temperature=1.0
        )
        test_dist_matches_reference(
            ctx, rows=4, d=8, k=4, top_p=0.9, temperature=1.0
        )
        # Match the graph op's unrestricted draw on both launch shapes.
        test_dist_matches_reference(
            ctx,
            rows=4,
            d=1024,
            k=-1,
            top_p=1.0,
            temperature=1.0,
            pass_min_p=False,
        )
        test_dist_matches_reference(
            ctx,
            rows=4,
            d=1024,
            k=-1,
            top_p=1.0,
            temperature=1.0,
            pass_min_p=False,
            single_block=True,
        )
        # Top-p alone still restricts the distribution.
        test_dist_matches_reference(
            ctx,
            rows=4,
            d=1024,
            k=-1,
            top_p=0.9,
            temperature=1.0,
            pass_min_p=False,
        )
        # Min-p alone must still mask and renormalize the staged weights.
        test_dist_matches_reference[.bfloat16](
            ctx, rows=4, d=257, k=-1, top_p=1.0, temperature=1.0, min_p=0.05
        )
        # Min-p masks weight out of the working distribution while the
        # sampling budget stays the unmasked mass, so the emitted row must
        # renormalize by the masked kept mass -- on both launch shapes, and
        # in particular when the whole row passes top-p at the first trial
        # (the regression the fuzzer found: the row summed to less than 1).
        test_dist_matches_reference(
            ctx, rows=4, d=1000, k=0, top_p=0.95, temperature=1.0, min_p=0.05
        )
        test_dist_matches_reference(
            ctx, rows=3, d=3, k=0, top_p=0.951, temperature=0.5, min_p=0.149
        )
        test_dist_matches_reference(
            ctx,
            rows=4,
            d=1000,
            k=0,
            top_p=0.95,
            temperature=1.0,
            min_p=0.05,
            single_block=True,
        )
        test_dist_matches_reference(
            ctx,
            rows=3,
            d=3,
            k=0,
            top_p=0.951,
            temperature=0.5,
            min_p=0.149,
            single_block=True,
        )
        test_dist_matches_reference(
            ctx,
            rows=4,
            d=512,
            k=40,
            top_p=0.9,
            temperature=0.7,
            min_p=0.02,
            single_block=True,
        )

        # A row with no usable distribution must emit zeros, never NaN: spec
        # decode reads `q == 0` as "no distribution for this row" and never
        # divides by it. Both launch shapes own that contract.
        test_degenerate_rows_emit_zero_dist(ctx)
        test_degenerate_rows_emit_zero_dist(ctx, single_block=True)

        # A pool row per request, at a stride wider than the vocabulary; an
        # odd stride narrows the vector stores to keep them aligned.
        test_dist_rows_write_their_pool_rows(ctx, rows=4, d=1000, pad=8)
        test_dist_rows_write_their_pool_rows(ctx, rows=4, d=1000, pad=3)
        test_dist_rows_write_their_pool_rows(ctx, rows=2, d=128256, pad=8)
        test_dist_rows_write_their_pool_rows(
            ctx, rows=4, d=1000, pad=3, single_block=True
        )

        test_token_in_its_distribution(ctx, rows=8, d=1024, k=32, top_p=0.9)
        # Real Llama-3.1-8B vocabulary width.
        test_token_in_its_distribution(ctx, rows=2, d=128256, k=40, top_p=0.95)
        # A vocabulary in the two-CTA window: too wide for one CTA's staging
        # budget, narrow enough to split across two.
        test_token_in_its_distribution(ctx, rows=2, d=98304, k=40, top_p=0.95)

        # Inkling 2's padded draft vocabulary: 201,024 columns, the 966 past
        # the 200,058 trained ones at -inf. The row stages as float32, about
        # 785 KiB, which fits one CTA's 216 KiB budget only once split four
        # ways (about 196 KiB each), so this takes the four-CTA cluster
        # kernel that production reaches. It runs the draft's fast path (no
        # top-k, top-p 1), then a top-k and a top-p cutoff that each land
        # inside a staircase of distinct head logits.
        for temperature in [1.0, 0.5]:
            test_partial_neg_inf_tail(
                ctx,
                rows=4,
                d=201024,
                unpadded=200058,
                k=-1,
                top_p=1.0,
                temperature=temperature,
            )
            test_partial_neg_inf_tail(
                ctx,
                rows=4,
                d=201024,
                unpadded=200058,
                k=40,
                top_p=1.0,
                temperature=temperature,
            )
            test_partial_neg_inf_tail(
                ctx,
                rows=4,
                d=201024,
                unpadded=200058,
                k=-1,
                top_p=0.3,
                temperature=temperature,
            )

        # One row split over four CTAs, then one that a single CTA holds.
        test_last_quantile_draws_a_token(ctx, d=200064)
        test_last_quantile_draws_a_token(ctx, d=49152)

        test_empirical_distribution(ctx, rows=8192, d=64, k=8, top_p=1.0)
        test_empirical_distribution(ctx, rows=8192, d=128, k=-1, top_p=0.9)
        test_empirical_distribution_cluster(
            ctx, launches=512, rows=8, d=64, k=8, top_p=1.0
        )
        test_empirical_distribution_cluster(
            ctx, launches=512, rows=8, d=128, k=-1, top_p=0.9
        )
        # Min-p leaves less mass in the row than the top-p budget counts. A
        # draw scaled by that larger mass gives the surplus to the last token.
        test_empirical_distribution[emit_dist=False](
            ctx, rows=8192, d=128, k=-1, top_p=0.9, min_p=0.05
        )
        test_empirical_distribution_cluster(
            ctx, launches=512, rows=8, d=128, k=-1, top_p=0.9, min_p=0.05
        )
