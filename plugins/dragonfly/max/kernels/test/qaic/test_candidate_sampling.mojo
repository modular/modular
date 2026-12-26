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
"""`dragonfly.vocab_shard_candidates` + `dragonfly.sample_candidates` against a
host reference and against `sampler.fused_token_sampling` over the whole row.

One device plays every rank: each rank's shard of a `[batch, vocab]` fp16 row
runs through the shard kernel into that rank's rows, as the allgather would
stack them, then the sampler runs over all of them.

- The candidates are each shard's largest logits, ties to the smallest index,
  and the shard's mass is its softmax sum from the host, to `exp_approx`'s
  accuracy.
- Greedy rows give the argmax.
- Sampled rows give the token `sampler.fused_token_sampling` gives on the
  gathered row for nearly every seed: the two share the rule and the draw,
  and differ only where that sampler's bisected threshold or its arithmetic
  differs from the exact one here.
- Many draws of one row follow the host's exact kept distribution.
"""

from std.math import exp, tanh
from std.memory import bitcast
from std.sys import exit
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from builtin_kernels.qaic.candidate_sampling import (
    CANDIDATE_SLOTS,
    SHARD_CANDIDATES,
    sample_candidates_cores,
    sample_candidates_kernel,
    vocab_shard_candidates_kernel,
)
from builtin_kernels.qaic.fused_token_sampling import fused_token_sampling_full

comptime NUM_CORES = DRAGONFLY_NUM_CORES
comptime KEY_ROWS = 32
comptime CAP = Float32(30.0)
"""Gemma 4's final logit softcap."""


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_unit(mut self) -> Float32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return Float32(self.s) * Float32(2.3283064e-10)


def _softcap(x: Float64) -> Float64:
    return tanh(x / Float64(CAP)) * Float64(CAP)


def _make_logits(batch: Int, vocab: Int, seed: UInt32) -> List[Float16]:
    """Logits near a served row's shape: a few likely tokens over a long,
    coarsely quantized tail, so fp16 ties are common."""
    var logits = List(length=batch * vocab, fill=Float16(0))
    var rng = Rng(s=seed)
    for i in range(batch * vocab):
        var u = rng.next_unit()
        var v = (u - Float32(0.5)) * Float32(12.0)
        if u > Float32(0.9999):
            v += Float32(14.0)
        logits[i] = v.cast[DType.float16]()
    return logits^


def _shards_on_device(
    ctx: DeviceContext,
    logits: List[Float16],
    temperature: List[Float32],
    batch: Int,
    vocab: Int,
    ranks: Int,
) raises -> List[UInt64]:
    """Each rank's candidate rows, stacked rank-major."""
    var shard = (vocab + ranks - 1) // ranks
    var keys = ctx.enqueue_create_buffer[DType.uint64](
        ranks * KEY_ROWS * CANDIDATE_SLOTS
    )
    var temp_dev = ctx.enqueue_create_buffer[DType.float32](batch)
    ctx.enqueue_copy(temp_dev, temperature.unsafe_ptr())
    var shard_fn = ctx.compile_function[vocab_shard_candidates_kernel]()
    for r in range(ranks):
        var lo = r * shard
        var cols = min(shard, vocab - lo)
        var shard_host = List(length=batch * cols, fill=Float16(0))
        for b in range(batch):
            for j in range(cols):
                shard_host[b * cols + j] = logits[b * vocab + lo + j]
        var shard_dev = ctx.enqueue_create_buffer[DType.float16](batch * cols)
        ctx.enqueue_copy(shard_dev, shard_host.unsafe_ptr())
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=min(NUM_CORES, batch)),
            shard_fn,
            keys.unsafe_ptr()
            .unsafe_offset(r * KEY_ROWS * CANDIDATE_SLOTS)
            .as_unsafe_any_origin(),
            shard_dev.unsafe_ptr().as_unsafe_any_origin(),
            temp_dev.unsafe_ptr().as_unsafe_any_origin(),
            batch,
            KEY_ROWS,
            cols,
            lo,
            CAP,
            min(NUM_CORES, batch),
        )
        ctx.synchronize()
    var out = List(length=ranks * KEY_ROWS * CANDIDATE_SLOTS, fill=UInt64(0))
    ctx.enqueue_copy(out.unsafe_ptr(), keys)
    ctx.synchronize()
    return out^


def _sample_on_device(
    ctx: DeviceContext,
    keys: List[UInt64],
    ranks: Int,
    temperature: List[Float32],
    top_k: List[Int64],
    top_p: List[Float32],
    min_p: List[Float32],
    seed: List[UInt64],
) raises -> List[Int64]:
    var batch = len(temperature)
    var keys_dev = ctx.enqueue_create_buffer[DType.uint64](len(keys))
    ctx.enqueue_copy(keys_dev, keys.unsafe_ptr())
    var t_dev = ctx.enqueue_create_buffer[DType.float32](batch)
    var k_dev = ctx.enqueue_create_buffer[DType.int64](batch)
    var p_dev = ctx.enqueue_create_buffer[DType.float32](batch)
    var mp_dev = ctx.enqueue_create_buffer[DType.float32](batch)
    var s_dev = ctx.enqueue_create_buffer[DType.uint64](batch)
    var ids_dev = ctx.enqueue_create_buffer[DType.int64](batch)
    ctx.enqueue_copy(t_dev, temperature.unsafe_ptr())
    ctx.enqueue_copy(k_dev, top_k.unsafe_ptr())
    ctx.enqueue_copy(p_dev, top_p.unsafe_ptr())
    ctx.enqueue_copy(mp_dev, min_p.unsafe_ptr())
    ctx.enqueue_copy(s_dev, seed.unsafe_ptr())
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=sample_candidates_cores(batch)),
        ctx.compile_function[sample_candidates_kernel](),
        ids_dev.unsafe_ptr().as_unsafe_any_origin(),
        keys_dev.unsafe_ptr().as_unsafe_any_origin(),
        t_dev.unsafe_ptr().as_unsafe_any_origin(),
        k_dev.unsafe_ptr().as_unsafe_any_origin(),
        p_dev.unsafe_ptr().as_unsafe_any_origin(),
        mp_dev.unsafe_ptr().as_unsafe_any_origin(),
        s_dev.unsafe_ptr().as_unsafe_any_origin(),
        ranks,
        KEY_ROWS,
        batch,
        CAP,
        sample_candidates_cores(batch),
    )
    var ids = List(length=batch, fill=Int64(0))
    ctx.enqueue_copy(ids.unsafe_ptr(), ids_dev)
    ctx.synchronize()
    return ids^


def _full_sampler(
    ctx: DeviceContext,
    logits: List[Float16],
    vocab: Int,
    temperature: List[Float32],
    top_k: List[Int64],
    top_p: List[Float32],
    min_p: List[Float32],
    seed: List[UInt64],
) raises -> List[Int64]:
    """`sampler.fused_token_sampling` over the softcapped float32 rows, as
    the gathered path feeds it."""
    var batch = len(temperature)
    var capped = List(length=batch * vocab, fill=Float32(0))
    for i in range(batch * vocab):
        capped[i] = Float32(_softcap(Float64(logits[i])))
    var l_dev = ctx.enqueue_create_buffer[DType.float32](batch * vocab)
    var t_dev = ctx.enqueue_create_buffer[DType.float32](batch)
    var k_dev = ctx.enqueue_create_buffer[DType.int64](batch)
    var p_dev = ctx.enqueue_create_buffer[DType.float32](batch)
    var mp_dev = ctx.enqueue_create_buffer[DType.float32](batch)
    var s_dev = ctx.enqueue_create_buffer[DType.uint64](batch)
    var ids_dev = ctx.enqueue_create_buffer[DType.int64](batch)
    ctx.enqueue_copy(l_dev, capped.unsafe_ptr())
    ctx.enqueue_copy(t_dev, temperature.unsafe_ptr())
    ctx.enqueue_copy(k_dev, top_k.unsafe_ptr())
    ctx.enqueue_copy(p_dev, top_p.unsafe_ptr())
    ctx.enqueue_copy(mp_dev, min_p.unsafe_ptr())
    ctx.enqueue_copy(s_dev, seed.unsafe_ptr())
    fused_token_sampling_full[dtype=DType.float32, num_cores=NUM_CORES](
        ids_dev.unsafe_ptr().as_unsafe_any_origin(),
        l_dev.unsafe_ptr().as_unsafe_any_origin(),
        k_dev.unsafe_ptr().as_unsafe_any_origin(),
        t_dev.unsafe_ptr().as_unsafe_any_origin(),
        p_dev.unsafe_ptr().as_unsafe_any_origin(),
        mp_dev.unsafe_ptr().as_unsafe_any_origin(),
        s_dev.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        vocab,
        ctx,
    )
    var ids = List(length=batch, fill=Int64(0))
    ctx.enqueue_copy(ids.unsafe_ptr(), ids_dev)
    ctx.synchronize()
    return ids^


def check_candidates(
    label: String,
    batch: Int,
    vocab: Int,
    ranks: Int,
    tie_row: Bool,
    flat_row: Bool = False,
) raises -> Bool:
    """Every rank's candidates and mass against the host."""
    print("== candidates", label, " batch=", batch, " vocab=", vocab)
    var logits = _make_logits(batch, vocab, UInt32(0xC0FFEE11))
    var shard = (vocab + ranks - 1) // ranks
    if tie_row:
        # A run of equal logits across rank 0's last kept slot.
        for j in range(SHARD_CANDIDATES + 20):
            logits[j * 7] = Float16(9.0)
    if flat_row:
        # Row 1 is one tie, more than the kernel's pick narrows to.
        for j in range(vocab):
            logits[vocab + j] = Float16(1.0)
    var temperature = List(length=batch, fill=Float32(1.0))
    for b in range(batch):
        temperature[b] = Float32(0.5) + Float32(b % 3) * Float32(0.5)
    var keys: List[UInt64]
    with DeviceContext.qaic() as ctx:
        keys = _shards_on_device(ctx, logits, temperature, batch, vocab, ranks)
    var passed = True
    for r in range(ranks):
        var lo = r * shard
        var cols = min(shard, vocab - lo)
        for b in range(batch):
            var row = r * KEY_ROWS + b
            # Host candidates: value descending, index ascending.
            var taken = List(length=cols, fill=False)
            for slot in range(SHARD_CANDIDATES):
                var best = -1
                for j in range(cols):
                    if taken[j]:
                        continue
                    if best < 0 or Float32(
                        logits[b * vocab + lo + j]
                    ) > Float32(logits[b * vocab + lo + best]):
                        best = j
                taken[best] = True
                var got = keys[row * CANDIDATE_SLOTS + slot]
                var want_value = bitcast[DType.uint16](
                    logits[b * vocab + lo + best]
                )
                var want = (UInt64(want_value) << 32) | UInt64(lo + best)
                if got != want:
                    print(
                        "  rank",
                        r,
                        "row",
                        b,
                        "slot",
                        slot,
                        "want",
                        want,
                        "got",
                        got,
                    )
                    passed = False
                    break
            var inv_t = 1.0 / Float64(temperature[b])
            var m = -1e30
            for j in range(cols):
                m = max(
                    m, _softcap(Float64(logits[b * vocab + lo + j])) * inv_t
                )
            var sum = 0.0
            for j in range(cols):
                sum += exp(
                    _softcap(Float64(logits[b * vocab + lo + j])) * inv_t - m
                )
            var mass = keys[row * CANDIDATE_SLOTS + SHARD_CANDIDATES]
            var got_m = Float64(bitcast[DType.float32](UInt32(mass >> 32)))
            var got_sum = Float64(
                bitcast[DType.float32](UInt32(mass & UInt64(0xFFFFFFFF)))
            )
            if (
                abs(got_m - m) > 1e-4 * max(1.0, abs(m))
                or abs(got_sum - sum) > 2e-3 * sum
            ):
                print(
                    "  rank",
                    r,
                    "row",
                    b,
                    "m",
                    got_m,
                    "want",
                    m,
                    "sum",
                    got_sum,
                    "want",
                    sum,
                )
                passed = False
        for b in range(batch, KEY_ROWS):
            if (
                UInt32(keys[(r * KEY_ROWS + b) * CANDIDATE_SLOTS] & 0xFFFFFFFF)
                != 0xFFFFFFFF
            ):
                print("  rank", r, "row", b, "past the batch holds a candidate")
                passed = False
    print("  ->", "PASS" if passed else "FAIL")
    return passed


def check_against_full_sampler(
    label: String,
    vocab: Int,
    ranks: Int,
    temperature: Float32,
    top_k: Int64,
    top_p: Float32,
    min_p: Float32,
    min_agreement: Float64,
) raises -> Bool:
    """32 rows, each its own logits and seed, through both samplers, four
    times over; the tokens must agree on at least `min_agreement` of them."""
    print(
        "== vs fused_token_sampling",
        label,
        " T=",
        temperature,
        " k=",
        top_k,
        " p=",
        top_p,
        " min_p=",
        min_p,
    )
    comptime batch = 32
    var logits = _make_logits(batch, vocab, UInt32(0x51A3F00D))
    var t = List(length=batch, fill=temperature)
    var k = List(length=batch, fill=top_k)
    var p = List(length=batch, fill=top_p)
    var mp = List(length=batch, fill=min_p)
    var agree = 0
    var total = 0
    with DeviceContext.qaic() as ctx:
        var keys = _shards_on_device(ctx, logits, t, batch, vocab, ranks)
        for round in range(4):
            var seed = List(length=batch, fill=UInt64(0))
            for b in range(batch):
                seed[b] = UInt64(1000 * round + 17 * b + 5)
            var got = _sample_on_device(ctx, keys, ranks, t, k, p, mp, seed)
            var want = _full_sampler(ctx, logits, vocab, t, k, p, mp, seed)
            for b in range(batch):
                total += 1
                if got[b] == want[b]:
                    agree += 1
    var rate = Float64(agree) / Float64(total)
    var passed = rate >= min_agreement
    print("  agreement", agree, "/", total, "->", "PASS" if passed else "FAIL")
    return passed


def check_distribution(vocab: Int, ranks: Int) raises -> Bool:
    """4096 draws of one row at T=1, top_k 64, top_p 0.95 against the host's
    exact kept distribution; the total variation must stay under 0.06."""
    print("== distribution vocab=", vocab)
    comptime batch = 32
    var one = _make_logits(1, vocab, UInt32(0xD157D157))
    # A flatter head than the default rows: many tokens in the kept set.
    for j in range(0, vocab, 4099):
        one[j] = Float16(8.0) + Float16(Float32(j % 7) * Float32(0.25))
    var logits = List(length=batch * vocab, fill=Float16(0))
    for b in range(batch):
        for j in range(vocab):
            logits[b * vocab + j] = one[j]
    var t = List(length=batch, fill=Float32(1.0))
    var k = List(length=batch, fill=Int64(64))
    var p = List(length=batch, fill=Float32(0.95))
    var mp = List(length=batch, fill=Float32(0.0))

    # The host's exact rule over the whole row.
    var z = List(length=vocab, fill=0.0)
    var m = -1e30
    for j in range(vocab):
        z[j] = _softcap(Float64(one[j]))
        m = max(m, z[j])
    var total = 0.0
    for j in range(vocab):
        z[j] = exp(z[j] - m)
        total += z[j]
    var order = List[Int]()
    for j in range(vocab):
        if z[j] > 1e-12:
            order.append(j)
    sort(Span(order), lambda a, b {imm}: z[a] > z[b])
    var kept = 0
    var mass = 0.0
    var i = 0
    while i < len(order):
        var j = i
        var level_mass = mass
        while j < len(order) and z[order[j]] == z[order[i]]:
            level_mass += z[order[j]]
            j += 1
        if j > 64 or level_mass > 0.95 * total:
            if kept == 0:
                kept = j
                mass = level_mass
            break
        kept = j
        mass = level_mass
        i = j

    var counts = List(length=vocab, fill=0)
    var draws = 0
    with DeviceContext.qaic() as ctx:
        var keys = _shards_on_device(ctx, logits, t, batch, vocab, ranks)
        for round in range(128):
            var seed = List(length=batch, fill=UInt64(0))
            for b in range(batch):
                seed[b] = UInt64(7919 * round + b)
            var got = _sample_on_device(ctx, keys, ranks, t, k, p, mp, seed)
            for b in range(batch):
                counts[Int(got[b])] += 1
                draws += 1
    var tv = 0.0
    var outside = 0
    var inside = List(length=vocab, fill=False)
    for e in range(kept):
        inside[order[e]] = True
        tv += abs(
            Float64(counts[order[e]]) / Float64(draws) - z[order[e]] / mass
        )
    for j in range(vocab):
        if counts[j] > 0 and not inside[j]:
            outside += counts[j]
    tv = 0.5 * (tv + Float64(outside) / Float64(draws))
    var passed = tv < 0.06
    print(
        "  kept",
        kept,
        " TV",
        tv,
        " outside",
        outside,
        "->",
        "PASS" if passed else "FAIL",
    )
    return passed


def check_greedy(vocab: Int, ranks: Int) raises -> Bool:
    """Checks that top_k 1 picks the row's largest logit."""
    print("== greedy vocab=", vocab)
    comptime batch = 8
    var logits = _make_logits(batch, vocab, UInt32(0x6EED1E55))
    # Above `_make_logits`' largest value, 20, so the row has one top token.
    for b in range(batch):
        logits[b * vocab + (b * 30011) % vocab] = Float16(24.0)
    var t = List(length=batch, fill=Float32(1.0))
    var k = List(length=batch, fill=Int64(1))
    var p = List(length=batch, fill=Float32(1.0))
    var mp = List(length=batch, fill=Float32(0.0))
    var seed = List(length=batch, fill=UInt64(3))
    var passed = True
    with DeviceContext.qaic() as ctx:
        var keys = _shards_on_device(ctx, logits, t, batch, vocab, ranks)
        var got = _sample_on_device(ctx, keys, ranks, t, k, p, mp, seed)
        for b in range(batch):
            if got[b] != Int64((b * 30011) % vocab):
                print("  row", b, "want", (b * 30011) % vocab, "got", got[b])
                passed = False
    print("  ->", "PASS" if passed else "FAIL")
    return passed


def main() raises:
    var results = [
        check_candidates("gemma4-tp4", 3, 262144, 4, False),
        check_candidates("tie-at-boundary", 2, 262144, 4, True),
        # Uneven shards: the last rank holds fewer columns.
        check_candidates("ragged", 2, 65543, 4, False),
        check_candidates("flat-row", 2, 262144, 4, False, flat_row=True),
        check_greedy(262144, 4),
        check_against_full_sampler(
            "default", 262144, 4, 1.0, 64, 0.95, 0.0, 0.97
        ),
        check_against_full_sampler("cold", 262144, 4, 0.6, 20, 0.9, 0.0, 0.97),
        check_against_full_sampler(
            "min_p", 262144, 4, 1.0, 64, 1.0, 0.05, 0.97
        ),
        check_distribution(262144, 4),
    ]
    var all_ok = True
    for r in results:
        if not r:
            all_ok = False
    print("==== summary ====")
    print("  all:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
