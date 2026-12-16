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
"""Token identity gate: with `deterministic=True`, a row's draw must not depend
on how many blocks run it.

`topk_topp_sampling_from_prob` splits a row across a group of blocks when the
batch is small (`coop_group_size`). With `deterministic=True` a request's token
has to be the same whichever group size the batch it landed in happens to get,
so this test draws every row once with one block and once with a split group,
and requires the same token (and, with `emit_dist`, the same distribution).
The default path sums in float and is not held to this.

Random rows almost never tell the routes apart: the float sums that feed the
draw round differently per route, and that only matters when the row's uniform
lands within a few ulps of a decision boundary. These cases put the boundary
there on purpose. Each one builds rows that sweep a knob one ulp at a time
across the boundary, with the uniform computed on the host from the row's seed
so the sweep is centered on it:

- `cdf`: the uniform sits on the cumulative-mass step between two heavy tokens
  (sweep: the second heavy token's logit).
- `pcut`: the top-p cutoff sits on a single token's mass, so acceptance turns
  on `p * z` (sweep: `top_p`).
- `pcut3`: the cutoff sits on the sum of three tokens' masses, which rounds by
  association order (sweep: `top_p`).
- `rand`: ordinary random rows over many draws, as a baseline.

Every case runs for float32 and bfloat16 logits, with and without min-p, and
with and without `emit_dist`.
"""

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from std.math import exp, gcd, log
from std.memory import bitcast
from std.random import Random
from std.sys import argv
from std.testing import assert_equal
from layout import TileTensor, row_major

from nn.sampling.topk_fi import coop_group_size, topk_topp_sampling_from_prob

comptime IDX = DType.int64
comptime BLOCK = 1024
# Rows per launch: eight rows times a group of sixteen fit one multiprocessor
# each on both B200 (148) and MI355 (256).
comptime ROWS = 8
# Ulps swept on each side of the boundary.
comptime SWEEP = 128
comptime D = 131072


def step_ulps(x: Float32, n: Int) -> Float32:
    """`x` moved `n` representable values away from zero (towards zero if n<0).
    """
    return bitcast[DType.float32](UInt32(Int(bitcast[DType.uint32](x)) + n))


def tail_logit(col: Int) -> Float32:
    """Light tokens: e^-26 .. e^-16, so they add mass but never lead."""
    var h = (col * 2654435761 + 12345) % 4_294_967_296
    return Float32(Float64(h) / 4_294_967_296.0 * 10.0 - 26.0)


def fine_logit(row: Int, col: Int) -> Float32:
    var h = (col * 2654435761 + row * 40503) % 4_294_967_296
    return Float32(Float64(h) / 4_294_967_296.0 * 12.0 - 6.0)


def coarse_logit(row: Int, col: Int) -> Float32:
    var h = (col * 2654435761 + row * 97) % 1_000_003
    return Float32(Float64(h) / 1_000_003.0 * 12.0 - 6.0)


def first_uniform(seed: UInt64) -> Float32:
    """The first uniform the kernel draws for `seed` at offset 0."""
    var g = Random(seed=seed, offset=0)
    return g.step_uniform()[0]


struct Batch(Movable):
    """Host description of `n` rows of `D` logits and their sampler settings."""

    var n: Int
    var logits: List[Float32]
    var top_p: List[Float32]
    var k: List[Int]
    var min_p: List[Float32]
    var seed: List[UInt64]

    def __init__(out self, n: Int):
        self.n = n
        self.logits = List[Float32](length=n * D, fill=0)
        self.top_p = List[Float32](length=n, fill=1)
        self.k = List[Int](length=n, fill=D)
        self.min_p = List[Float32](length=n, fill=0)
        self.seed = List[UInt64](length=n, fill=0)

    def set_row_tail(mut self, row: Int):
        for col in range(D):
            self.logits[row * D + col] = tail_logit(col)


struct Layout(Copyable):
    """Where the heavy tokens of a case sit, and the light-token mass."""

    var heavy: List[Int]
    var tail_total: Float64
    var tail_before: List[Float64]

    def __init__(out self, var heavy: List[Int]):
        self.heavy = heavy^
        self.tail_total = 0
        self.tail_before = List[Float64]()
        var sums = List[Float64](length=D + 1, fill=0)
        var run = Float64(0)
        for col in range(D):
            var is_heavy = False
            for h in self.heavy:
                if h == col:
                    is_heavy = True
            if not is_heavy:
                run += Float64(exp(tail_logit(col)))
            sums[col + 1] = run
        self.tail_total = run
        for h in self.heavy:
            self.tail_before.append(sums[h])


def seed_for(z: Float64, lo: Float64, hi: Float64) -> UInt64:
    """First seed whose first draw `u = U * z` lies in `[lo, hi]`."""
    for s in range(1, 200000):
        var u = Float64(first_uniform(UInt64(s))) * z
        if u >= lo and u <= hi:
            return UInt64(s)
    return 0


def build_cdf(a_first: Bool, bf16: Bool, min_p: Float32) -> Batch:
    """Uniform on the cumulative step after the first of two heavy tokens."""
    var ia = 100 if a_first else 100003
    var ib = 100003 if a_first else 100
    var lay = Layout([ia, ib])
    var tb_a = lay.tail_before[0]
    var tb_b = lay.tail_before[1]
    var b = Batch(2 * SWEEP)
    # Heavy token A has logit 0 (weight 1); B's weight is solved so that the
    # cumulative step after the first token falls at `u`.
    var u_lo = Float64(0.55) if a_first else Float64(0.2)
    var u_hi = Float64(0.85) if a_first else Float64(0.4)
    var seed = UInt64(0)
    var e2 = Float64(0)
    for s in range(1, 200000):
        var uu = Float64(first_uniform(UInt64(s)))
        if uu < u_lo or uu > u_hi:
            continue
        var t = lay.tail_total
        if a_first:
            var step = tb_a + 1.0
            e2 = step / uu - 1.0 - t
        else:
            e2 = (uu * (1.0 + t) - tb_b) / (1.0 - uu)
        seed = UInt64(s)
        break
    var l2 = log(Float32(e2))
    for j in range(2 * SWEEP):
        b.set_row_tail(j)
        b.logits[j * D + ia] = 0
        b.logits[j * D + ib] = step_ulps(l2, j - SWEEP)
        b.top_p[j] = 1
        b.k[j] = D
        b.min_p[j] = min_p
        b.seed[j] = seed
    return b^


def build_pcut(a_first: Bool, bf16: Bool, min_p: Float32, three: Bool) -> Batch:
    """Top-p cutoff on the mass above the pivot token, swept in `top_p`."""
    var heavy: List[Int]
    var logit: List[Float32]
    if three:
        # Mass above the pivot is e1 + e2 + e3; the pivot is the fourth.
        heavy = [50, 40000, 90000, 120000] if a_first else [
            120000,
            90000,
            40000,
            50,
        ]
        logit = [
            Float32(0),
            log(Float32(0.61803)),
            log(Float32(0.27182)),
            log(Float32(0.2)),
        ]
    else:
        heavy = [100, 100003] if a_first else [100003, 100]
        logit = [Float32(0), log(Float32(0.5))]
    if bf16:
        for i in range(len(logit)):
            logit[i] = logit[i].cast[DType.bfloat16]().cast[DType.float32]()
    var lay = Layout(heavy.copy())
    var n = len(heavy)
    var e = List[Float64]()
    for i in range(n):
        e.append(Float64(exp(logit[i])))
    var z = lay.tail_total
    for i in range(n):
        z += e[i]
    var pivot = n - 1
    var mass_above = Float64(0)
    for i in range(n - 1):
        mass_above += e[i]
    # The draw has to land on the pivot: find the cumulative range it owns.
    var before = lay.tail_before[pivot]
    for i in range(n):
        if heavy[i] < heavy[pivot]:
            before += e[i]
    var seed = seed_for(z, before + 0.02, before + e[pivot] - 0.02)
    var p0 = Float32(mass_above / z)
    var b = Batch(2 * SWEEP)
    for j in range(2 * SWEEP):
        b.set_row_tail(j)
        for i in range(n):
            b.logits[j * D + heavy[i]] = logit[i]
        b.top_p[j] = step_ulps(p0, j - SWEEP)
        b.k[j] = 50
        b.min_p[j] = min_p
        b.seed[j] = seed
    return b^


struct Counts(Copyable):
    var n: Int
    var token: Int
    var dist: Int

    def __init__(out self):
        self.n = 0
        self.token = 0
        self.dist = 0


def launch[
    dtype: DType, emit_dist: Bool
](
    ctx: DeviceContext,
    logits: DeviceBuffer[dtype],
    seeds: DeviceBuffer[DType.uint64],
    ks: DeviceBuffer[IDX],
    ps: DeviceBuffer[DType.float32],
    mps: DeviceBuffer[DType.float32],
    temps: DeviceBuffer[DType.float32],
    r0: Int,
    offset: UInt64,
    group: Int,
    tokens: HostBuffer[IDX],
    dist: HostBuffer[DType.float32],
) raises:
    var lg = logits.create_sub_buffer[dtype](r0 * D, ROWS * D)
    var sd = seeds.create_sub_buffer[DType.uint64](r0, ROWS)
    var kk = ks.create_sub_buffer[IDX](r0, ROWS)
    var pp = ps.create_sub_buffer[DType.float32](r0, ROWS)
    var mp = mps.create_sub_buffer[DType.float32](r0, ROWS)
    var tt = temps.create_sub_buffer[DType.float32](r0, ROWS)
    var tokens_dev = ctx.enqueue_create_buffer[IDX](ROWS)
    var dist_dev = ctx.enqueue_create_buffer[DType.float32](
        ROWS * D if emit_dist else 1
    )
    topk_topp_sampling_from_prob[
        from_logits=True, emit_dist=emit_dist, dist_dtype=DType.float32
    ](
        ctx,
        TileTensor(lg, row_major(ROWS, D)),
        TileTensor(tokens_dev, row_major(ROWS)),
        D,
        deterministic=True,
        rng_seed=TileTensor(sd, row_major(ROWS))
        .as_unsafe_any_origin()
        .as_imm(),
        rng_offset=offset,
        top_k_arr=TileTensor(kk, row_major(ROWS))
        .as_unsafe_any_origin()
        .as_imm(),
        top_p_arr=TileTensor(pp, row_major(ROWS))
        .as_unsafe_any_origin()
        .as_imm(),
        temperature=TileTensor(tt, row_major(ROWS))
        .as_unsafe_any_origin()
        .as_imm(),
        min_p=TileTensor(mp, row_major(ROWS)).as_unsafe_any_origin().as_imm(),
        out_dist=TileTensor(
            dist_dev, row_major(ROWS, D) if emit_dist else row_major(1, 1)
        ).as_unsafe_any_origin(),
        num_coop_blocks=group,
    )
    ctx.enqueue_copy(tokens, tokens_dev)
    ctx.enqueue_copy(dist, dist_dev)
    ctx.synchronize()
    _ = tokens_dev^
    _ = dist_dev^


def compare[
    dtype: DType, emit_dist: Bool
](
    ctx: DeviceContext,
    name: String,
    b: Batch,
    group: Int,
    n_offsets: Int,
    temperature: Float32 = 1.0,
) raises -> Counts:
    var host = ctx.enqueue_create_host_buffer[dtype](b.n * D)
    for i in range(b.n * D):
        host[i] = b.logits[i].cast[dtype]()
    var logits = ctx.enqueue_create_buffer[dtype](b.n * D)
    ctx.enqueue_copy(logits, host)
    var seeds_h = ctx.enqueue_create_host_buffer[DType.uint64](b.n)
    var ks_h = ctx.enqueue_create_host_buffer[IDX](b.n)
    var ps_h = ctx.enqueue_create_host_buffer[DType.float32](b.n)
    var mps_h = ctx.enqueue_create_host_buffer[DType.float32](b.n)
    var ts_h = ctx.enqueue_create_host_buffer[DType.float32](b.n)
    for i in range(b.n):
        seeds_h[i] = b.seed[i]
        ks_h[i] = Scalar[IDX](b.k[i])
        ps_h[i] = b.top_p[i]
        mps_h[i] = b.min_p[i]
        ts_h[i] = temperature
    var seeds = ctx.enqueue_create_buffer[DType.uint64](b.n)
    var ks = ctx.enqueue_create_buffer[IDX](b.n)
    var ps = ctx.enqueue_create_buffer[DType.float32](b.n)
    var mps = ctx.enqueue_create_buffer[DType.float32](b.n)
    var ts = ctx.enqueue_create_buffer[DType.float32](b.n)
    ctx.enqueue_copy(seeds, seeds_h)
    ctx.enqueue_copy(ks, ks_h)
    ctx.enqueue_copy(ps, ps_h)
    ctx.enqueue_copy(mps, mps_h)
    ctx.enqueue_copy(ts, ts_h)

    var used = coop_group_size(ctx, ROWS, BLOCK, D // gcd(8, D), group)
    if used != group:
        print(
            String(
                t"{name}: requested group {group} but the device gives {used}"
            )
        )
    var t1 = ctx.enqueue_create_host_buffer[IDX](ROWS)
    var t2 = ctx.enqueue_create_host_buffer[IDX](ROWS)
    var d1 = ctx.enqueue_create_host_buffer[DType.float32](
        ROWS * D if emit_dist else 1
    )
    var d2 = ctx.enqueue_create_host_buffer[DType.float32](
        ROWS * D if emit_dist else 1
    )
    var c = Counts()
    for off in range(n_offsets):
        for r0 in range(0, b.n, ROWS):
            launch[dtype, emit_dist](
                ctx, logits, seeds, ks, ps, mps, ts, r0, UInt64(off), 1, t1, d1
            )
            launch[dtype, emit_dist](
                ctx,
                logits,
                seeds,
                ks,
                ps,
                mps,
                ts,
                r0,
                UInt64(off),
                group,
                t2,
                d2,
            )
            for r in range(ROWS):
                c.n += 1
                if t1[r] != t2[r]:
                    c.token += 1
                    if c.token <= 2:
                        print(
                            String(
                                t"  MISMATCH {name} row={r0 + r} off={off}"
                                t" single={t1[r]} split={t2[r]}"
                                t" seed={b.seed[r0 + r]}"
                                t" u={first_uniform(b.seed[r0 + r])}"
                                t" top_p={b.top_p[r0 + r]}"
                            )
                        )
                comptime if emit_dist:
                    var diff = False
                    for col in range(D):
                        if d1[r * D + col] != d2[r * D + col]:
                            diff = True
                            break
                    if diff:
                        c.dist += 1
    print(
        String(
            t"RESULT {name} {dtype} emit_dist={emit_dist} group={group}"
            t" rows={c.n} token_mismatch={c.token} dist_mismatch={c.dist}"
        )
    )
    _ = logits^
    return c^


def run_family[
    dtype: DType, emit_dist: Bool
](ctx: DeviceContext, group: Int) raises -> Int:
    var bad = 0
    var bf16 = dtype == DType.bfloat16
    for first in [True, False]:
        for min_p in [Float32(0), Float32(1e-4)]:
            var tag = String(t"cdf a_first={first} min_p={min_p}")
            var b1 = build_cdf(first, bf16, min_p)
            var c1 = compare[dtype, emit_dist](ctx, tag, b1, group, 1)
            bad += c1.token + c1.dist
            for three in [False, True]:
                var b2 = build_pcut(first, bf16, min_p, three)
                var c2 = compare[dtype, emit_dist](
                    ctx,
                    String(
                        t"{'pcut3' if three else 'pcut'} a_first={first} min_p={min_p}"
                    ),
                    b2,
                    group,
                    1,
                )
                bad += c2.token + c2.dist
    return bad


def run_random[
    dtype: DType, emit_dist: Bool
](ctx: DeviceContext, group: Int, n_offsets: Int) raises -> Int:
    var b = Batch(ROWS * 4)
    for r in range(b.n):
        for col in range(D):
            b.logits[r * D + col] = coarse_logit(
                r, col
            ) if dtype == DType.bfloat16 else fine_logit(r, col)
        b.top_p[r] = 0.95
        b.k[r] = 50
        b.seed[r] = UInt64(1234 + r)
    var c = compare[dtype, emit_dist](ctx, "rand", b, group, n_offsets)
    return c.token + c.dist


def main() raises:
    var n_offsets = 64
    with DeviceContext() as ctx:
        var bad = 0
        for group in [2, 4, 8, 16]:
            bad += run_family[DType.float32, False](ctx, group)
            bad += run_family[DType.bfloat16, False](ctx, group)
            bad += run_family[DType.float32, True](ctx, group)
            bad += run_family[DType.bfloat16, True](ctx, group)
            bad += run_random[DType.float32, False](ctx, group, n_offsets)
            bad += run_random[DType.bfloat16, False](ctx, group, n_offsets)
        print(String(t"TOTAL mismatches={bad}"))
        assert_equal(bad, 0)
