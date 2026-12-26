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
"""A sampled token from vocab-sharded logits, without gathering them.

`dragonfly.vocab_shard_candidates` runs on every tensor-parallel rank over
that rank's logits shard. For each row it keeps the shard's
`SHARD_CANDIDATES` largest logits with their vocab indices, and the shard's
softmax mass: its largest softcapped logit over the temperature, `m`, and
the sum of `exp(z - m)` over the shard, where `z` is each softcapped logit
over the temperature. `dragonfly.sample_candidates` then samples each row on
one rank from every rank's candidates, with the rule and the draw of
`sampler.fused_token_sampling` (`fused_token_sampling.mojo`):

- the row's mass is the ranks' masses rescaled to the row's largest `z`, so
  `top_p` is a share of the whole vocab's mass, as it is there;
- the kept set is `{p >= tau}` for the smallest `tau` at which at most
  `top_k` tokens and at most `top_p` of the mass remain, or the most likely
  tokens when no `tau` passes; `min_p` then raises `tau` to
  `min_p * max(p)`;
- the draw walks the kept set by vocab index with that sampler's Philox
  uniform for the row.

The sampler searches for `tau` by bisection; here the candidates are few
enough to sort, so `tau` is exact.

Each rank keeps one candidate more than the largest `top_k` it serves
(`CANDIDATE_MAX_TOP_K`), which makes the candidates enough: every token a rank
left out is no more likely than all of its candidates, so any `tau` that
would keep one also keeps `SHARD_CANDIDATES` of that rank's candidates, more
than `top_k` allows. The `tau` the rule settles on, its count and its mass,
and so the kept set, come from the candidates alone.

A rank's row is `CANDIDATE_SLOTS` uint64s: the candidates, each
`(float16 bits << 32) | vocab index`, the largest first, then
`(bits of m << 32) | bits of the sum`. The rows travel as fp16
`[key_rows, 4 * CANDIDATE_SLOTS]`, because the allgather between the two ops
moves fp16; rows past the batch hold no candidates.
"""

import extensibility
from extensibility import (
    Input,
    Output,
    Tensor,
    TileTensorable,
)

from std.math import ceildiv, iota
from std.memory import bitcast
from std.sys import align_of, simd_width_of
from std.utils.numerics import min_or_neg_inf

from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max.hvx_math import tanh as hvx_tanh
from qaic_max.sync import sync_threads
from qaic_max.target import npu_core_idx, npu_thread_idx
from qaic_max.vtcm import VTCMAllocator

from ._device import DRAGONFLY
from .declarative import LaunchConfig
from .fused_token_sampling import (
    _NUM_COMPUTE_THREADS,
    _W,
    _shifted_prob,
    philox_uniform,
)
from .softmax.reduce import reduce_max
from .topk import _topk_row
from .utils import DRAGONFLY_NUM_CORES

comptime SHARD_CANDIDATES = 65
"""Candidates per rank and row: one more than `CANDIDATE_MAX_TOP_K`."""

comptime CANDIDATE_MAX_TOP_K = SHARD_CANDIDATES - 1
"""The largest `top_k` the candidates sample exactly."""

comptime CANDIDATE_SLOTS = SHARD_CANDIDATES + 1
"""The uint64s per rank and row: the candidates, then the shard's mass."""

comptime CANDIDATE_MAX_RANKS = 16
"""The most ranks `dragonfly.sample_candidates` takes candidates from."""

comptime _NO_INDEX: UInt32 = 0xFFFFFFFF
"""The index of a slot that holds no candidate."""

comptime _EMPTY: UInt64 = (UInt64(0xFC00) << 32) | UInt64(_NO_INDEX)
"""A slot with no candidate: -inf, at no index."""

comptime _F16_W = simd_width_of[
    DType.float16, target=default_qaic_accelerator()
]()

comptime _POOL = 1024
"""The most of a slice's elements `_slice_top` narrows its pick to; a slice
with more at or above its bound takes the full scan."""


@inline(.always)
def _softcap[
    width: Int
](x: SIMD[DType.float32, width], cap: Float32) -> SIMD[DType.float32, width]:
    """`tanh(x / cap) * cap`, as the sampled path's logits get, or `x` when
    `cap` is 0."""
    if cap == Float32(0):
        return x
    # The HVX tanh takes a reciprocal where the stdlib's divides, and a
    # float32 vector divide is scalar on HVX; so is `x / cap`.
    return hvx_tanh(x * (Float32(1) / cap)) * cap


@inline(.always)
def _pack_candidate(value: Float16, index: Int) -> UInt64:
    return (UInt64(bitcast[DType.uint16](value)) << 32) | UInt64(UInt32(index))


# The loops stay out of line, as in `fused_token_sampling.mojo`: vector loops
# written inline in a kernel entry can hang it.


@inline(.never)
def _copy_slice(
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    n: Int,
):
    """Copies `src[0:n]` to `dst[0:n]`."""
    var vec_end = (n // _F16_W) * _F16_W
    var i = 0
    while i < vec_end:
        dst.unsafe_store(i, src.unsafe_load[width=_F16_W](i))
        i += _F16_W
    while i < n:
        dst.unsafe_store(i, src.unsafe_load(i))
        i += 1


@inline(.never)
def _slice_mass(
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    n: Int,
    inv_t: Float32,
    cap: Float32,
    stats: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """Writes `stats[0] = m`, the largest softcapped `x` times `inv_t`, and
    `stats[1]`, the sum of `exp(z - m)` over `x`; -inf and 0 for an empty
    slice."""
    if n == 0:
        stats.unsafe_store(0, min_or_neg_inf[DType.float32]())
        stats.unsafe_store(1, Float32(0))
        return
    var vec_end = (n // _W) * _W
    var acc = SIMD[DType.float32, _W](min_or_neg_inf[DType.float32]())
    var i = 0
    while i < vec_end:
        acc = max(acc, x.unsafe_load[width=_W](i).cast[DType.float32]())
        i += _W
    var top = reduce_max(acc)[0]
    while i < n:
        top = max(top, x.unsafe_load(i).cast[DType.float32]())
        i += 1
    var m = _softcap[1](top, cap)[0] * inv_t
    var sum_acc = SIMD[DType.float32, _W](0)
    i = 0
    while i < vec_end:
        var c = _softcap[_W](
            x.unsafe_load[width=_W](i).cast[DType.float32](), cap
        )
        sum_acc += _shifted_prob[DType.float32, _W](c, inv_t, m)
        i += _W
    var sum = sum_acc.reduce_add()
    while i < n:
        var c = _softcap[1](x.unsafe_load(i).cast[DType.float32](), cap)
        sum += _shifted_prob[DType.float32, 1](c, inv_t, m)[0]
        i += 1
    stats.unsafe_store(0, m)
    stats.unsafe_store(1, sum)


@inline(.never)
def _slice_top(
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    values: Pointer[Float16, MutUnsafeAnyOrigin],
    indices: Pointer[Int32, MutUnsafeAnyOrigin],
    pool_values: Pointer[Float16, MutUnsafeAnyOrigin],
    pool_indices: Pointer[Int32, MutUnsafeAnyOrigin],
    n: Int,
    k: Int,
):
    """The `k` largest of `x[0:n]` by value, ties to the smallest index, in
    `values`/`indices`, largest first; `k` is at most `2 * _F16_W`.
    `pool_values`/`pool_indices` hold `_POOL` entries of scratch. May
    overwrite the picks in `x`.

    A full pick scans the slice twice per candidate. Instead, the `k`-th
    largest of `2 * _F16_W` lane maxima, which are elements of `x`, bounds
    the `k`-th largest of `x` from below, so the elements at or above it,
    in index order, hold the pick and its ties; the pick runs over those.
    """
    comptime W = _F16_W
    comptime assert (
        SHARD_CANDIDATES <= 2 * W
    ), "_slice_top bounds its pick with 2 * _F16_W lane maxima"
    if n <= _POOL:
        _topk_row[DType.float16, W](x, values, indices, n, k)
        return
    var vec_end = (n // (2 * W)) * (2 * W)
    var acc0 = SIMD[DType.float16, W](min_or_neg_inf[DType.float16]())
    var acc1 = acc0
    var i = 0
    while i < vec_end:
        acc0 = max(acc0, x.unsafe_load[width=W](i))
        acc1 = max(acc1, x.unsafe_load[width=W](i + W))
        i += 2 * W
    pool_values.unsafe_store(0, acc0)
    pool_values.unsafe_store(W, acc1)
    _topk_row[DType.float16, W](pool_values, values, indices, 2 * W, k)
    var bound = values.unsafe_load(k - 1)

    var count = 0
    var lane_ids = iota[DType.int16, W]()
    var none = SIMD[DType.int16, W](W)
    var full_end = (n // W) * W
    i = 0
    while i < full_end:
        var at_least = x.unsafe_load[width=W](i).ge(bound)
        if at_least.reduce_or():
            var lanes = at_least.select(lane_ids, none)
            var lane = Int(lanes.reduce_min())
            while lane < W:
                if count == _POOL:
                    _topk_row[DType.float16, W](x, values, indices, n, k)
                    return
                pool_values.unsafe_store(count, x.unsafe_load(i + lane))
                pool_indices.unsafe_store(count, Int32(i + lane))
                count += 1
                lanes = lanes.eq(SIMD[DType.int16, W](lane)).select(none, lanes)
                lane = Int(lanes.reduce_min())
        i += W
    while i < n:
        if x.unsafe_load(i) >= bound:
            if count == _POOL:
                _topk_row[DType.float16, W](x, values, indices, n, k)
                return
            pool_values.unsafe_store(count, x.unsafe_load(i))
            pool_indices.unsafe_store(count, Int32(i))
            count += 1
        i += 1
    _topk_row[DType.float16, W](pool_values, values, indices, count, k)
    for j in range(k):
        indices.unsafe_store(
            j, pool_indices.unsafe_load(Int(indices.unsafe_load(j)))
        )


@inline(.never)
def _merge_row(
    dst: Pointer[UInt64, MutUnsafeAnyOrigin],
    values: Pointer[Float16, MutUnsafeAnyOrigin],
    indices: Pointer[Int32, MutUnsafeAnyOrigin],
    counts: Pointer[Int32, MutUnsafeAnyOrigin],
    starts: Pointer[Int32, MutUnsafeAnyOrigin],
    stats: Pointer[Float32, MutUnsafeAnyOrigin],
    heads: Pointer[Int32, MutUnsafeAnyOrigin],
    vocab_start: Int,
):
    """Merges the compute threads' sorted candidates into the row's
    `SHARD_CANDIDATES`, largest first with ties to the smallest index, and
    their masses into the row's.

    Thread `t`'s candidates are `values`/`indices[t * SHARD_CANDIDATES ..]`,
    `counts[t]` of them, indexed from `starts[t]` in the shard; its mass is
    `stats[2 * t .. 2 * t + 2]`. `heads` is scratch for one index per
    thread.
    """
    for t in range(_NUM_COMPUTE_THREADS):
        heads.unsafe_store(t, Int32(0))
    for slot in range(SHARD_CANDIDATES):
        var best = -1
        var best_value = Float32(0)
        var best_index = 0
        for t in range(_NUM_COMPUTE_THREADS):
            var head = Int(heads.unsafe_load(t))
            if head >= Int(counts.unsafe_load(t)):
                continue
            var at = t * SHARD_CANDIDATES + head
            var value = values.unsafe_load(at).cast[DType.float32]()
            var index = Int(starts.unsafe_load(t)) + Int(
                indices.unsafe_load(at)
            )
            if (
                best < 0
                or value > best_value
                or (value == best_value and index < best_index)
            ):
                best = t
                best_value = value
                best_index = index
        if best < 0:
            dst.unsafe_store(slot, _EMPTY)
            continue
        var best_head = Int(heads.unsafe_load(best))
        dst.unsafe_store(
            slot,
            _pack_candidate(
                values.unsafe_load(best * SHARD_CANDIDATES + best_head),
                vocab_start + best_index,
            ),
        )
        heads.unsafe_store(best, Int32(best_head + 1))

    var m = min_or_neg_inf[DType.float32]()
    for t in range(_NUM_COMPUTE_THREADS):
        m = max(m, stats.unsafe_load(2 * t))
    var sum = Float32(0)
    for t in range(_NUM_COMPUTE_THREADS):
        var part = stats.unsafe_load(2 * t + 1)
        if part > Float32(0):
            sum += (
                part
                * _shifted_prob[DType.float32, 1](
                    stats.unsafe_load(2 * t), Float32(1), m
                )[0]
            )
    dst.unsafe_store(
        SHARD_CANDIDATES,
        (UInt64(bitcast[DType.uint32](m)) << 32)
        | UInt64(bitcast[DType.uint32](sum)),
    )


@inline(.never)
def _empty_rows(dst: Pointer[UInt64, MutUnsafeAnyOrigin], rows: Int):
    for i in range(rows * CANDIDATE_SLOTS):
        dst.unsafe_store(i, _EMPTY)


@inline(.never)
def vocab_shard_candidates_kernel(
    dst: Pointer[UInt64, MutUnsafeAnyOrigin],
    logits: Pointer[Float16, MutUnsafeAnyOrigin],
    temperature: Pointer[Float32, MutUnsafeAnyOrigin],
    batch: Int,
    key_rows: Int,
    vocab: Int,
    vocab_start: Int,
    cap: Float32,
    num_cores: Int,
):
    """Each row's candidates and mass over this rank's shard in
    `dst[row * CANDIDATE_SLOTS ..]`.

    Core `c` takes rows `c`, `c + num_cores`, ...;
    its compute threads split a row's columns, each copying its slice to
    VTCM, measuring its mass and picking its top candidates there, and
    thread 0 merges them.
    """
    var core = Int(npu_core_idx())
    var thread = UInt32(npu_thread_idx())
    var slice_cols = ceildiv(ceildiv(vocab, _NUM_COMPUTE_THREADS), _F16_W) * (
        _F16_W
    )

    var vtcm = VTCMAllocator()
    var slices = vtcm.alloc[Float16](_NUM_COMPUTE_THREADS * slice_cols)
    var values = vtcm.alloc[Float16](_NUM_COMPUTE_THREADS * SHARD_CANDIDATES)
    var indices = vtcm.alloc[Int32, align_of[Int32]()](
        _NUM_COMPUTE_THREADS * SHARD_CANDIDATES
    )
    var counts = vtcm.alloc[Int32, align_of[Int32]()](_NUM_COMPUTE_THREADS)
    var starts = vtcm.alloc[Int32, align_of[Int32]()](_NUM_COMPUTE_THREADS)
    var stats = vtcm.alloc[Float32, align_of[Float32]()](
        2 * _NUM_COMPUTE_THREADS
    )
    var heads = vtcm.alloc[Int32, align_of[Int32]()](_NUM_COMPUTE_THREADS)
    var pool_values = vtcm.alloc[Float16](_NUM_COMPUTE_THREADS * _POOL)
    var pool_indices = vtcm.alloc[Int32, align_of[Int32]()](
        _NUM_COMPUTE_THREADS * _POOL
    )

    for row in range(core, batch, num_cores):
        if thread < UInt32(_NUM_COMPUTE_THREADS):
            var t = Int(thread)
            var c0 = (vocab * t) // _NUM_COMPUTE_THREADS
            var c1 = (vocab * (t + 1)) // _NUM_COMPUTE_THREADS
            var n = c1 - c0
            var mine = slices.unsafe_offset(t * slice_cols)
            var inv_t = Float32(1) / max(
                temperature.unsafe_load(row), Float32(1e-6)
            )
            _copy_slice(mine, logits.unsafe_offset(row * vocab + c0), n)
            _slice_mass(mine, n, inv_t, cap, stats.unsafe_offset(2 * t))
            var k = min(n, SHARD_CANDIDATES)
            _slice_top(
                mine,
                values.unsafe_offset(t * SHARD_CANDIDATES),
                indices.unsafe_offset(t * SHARD_CANDIDATES),
                pool_values.unsafe_offset(t * _POOL),
                pool_indices.unsafe_offset(t * _POOL),
                n,
                k,
            )
            counts.unsafe_store(t, Int32(k))
            starts.unsafe_store(t, Int32(c0))
        sync_threads(thread)
        if thread == 0:
            _merge_row(
                dst.unsafe_offset(row * CANDIDATE_SLOTS),
                values,
                indices,
                counts,
                starts,
                stats,
                heads,
                vocab_start,
            )
        sync_threads(thread)

    if core == 0 and thread == 0 and key_rows > batch:
        _empty_rows(
            dst.unsafe_offset(batch * CANDIDATE_SLOTS), key_rows - batch
        )


@inline(.never)
def _sort_by_id(
    p: Pointer[Float32, MutUnsafeAnyOrigin],
    ids: Pointer[Int32, MutUnsafeAnyOrigin],
    n: Int,
):
    """Sorts `ids[0:n]` ascending, carrying `p`."""
    for i in range(1, n):
        var pi = p.unsafe_load(i)
        var ii = ids.unsafe_load(i)
        var j = i - 1
        while j >= 0 and ids.unsafe_load(j) > ii:
            p.unsafe_store(j + 1, p.unsafe_load(j))
            ids.unsafe_store(j + 1, ids.unsafe_load(j))
            j -= 1
        p.unsafe_store(j + 1, pi)
        ids.unsafe_store(j + 1, ii)


@inline(.never)
def _sample_row(
    keys: Pointer[UInt64, MutUnsafeAnyOrigin],
    p: Pointer[Float32, MutUnsafeAnyOrigin],
    ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_ranks: Int,
    rows_per_rank: Int,
    b: Int,
    inv_t: Float32,
    k: Int,
    top_p: Float32,
    min_p: Float32,
    seed: UInt64,
    cap: Float32,
) -> Int64:
    """Row `b`'s token from every rank's candidates; `p` and `ids` hold
    `num_ranks * SHARD_CANDIDATES` entries of scratch."""
    # Each rank's candidates come largest first and p rises with the logit,
    # so merging the ranks gives the row's p in descending order. The walk
    # below reads at most `k + 1` of them and the rest of the level the last
    # one is in, so the merge stops there.
    var heads = SIMD[DType.int32, CANDIDATE_MAX_RANKS](0)
    var n = 0
    var z_max = Float32(0)
    var last_p = Float32(0)
    while True:
        var best = -1
        var best_value = Float32(0)
        var best_key = UInt64(0)
        for r in range(num_ranks):
            var h = Int(heads[r])
            if h >= SHARD_CANDIDATES:
                continue
            var key = keys.unsafe_load(
                (r * rows_per_rank + b) * CANDIDATE_SLOTS + h
            )
            if UInt32(key & UInt64(0xFFFFFFFF)) == _NO_INDEX:
                # Empty slots end a rank's list.
                heads[r] = Int32(SHARD_CANDIDATES)
                continue
            var value = bitcast[DType.float16](UInt16(key >> 32)).cast[
                DType.float32
            ]()
            if best < 0 or value > best_value:
                best = r
                best_value = value
                best_key = key
        if best < 0:
            break
        var z = _softcap[1](best_value, cap)[0] * inv_t
        if n == 0:
            z_max = z
        var prob = _shifted_prob[DType.float32, 1](z, Float32(1), z_max)[0]
        if n > k and prob < last_p:
            break
        heads[best] += 1
        p.unsafe_store(n, prob)
        ids.unsafe_store(n, Int32(UInt32(best_key & UInt64(0xFFFFFFFF))))
        last_p = prob
        n += 1
    if n == 0:
        return 0

    # The row's mass relative to its largest z, as the sampler sums it.
    var total = Float32(0)
    for r in range(num_ranks):
        var mass = keys.unsafe_load(
            (r * rows_per_rank + b) * CANDIDATE_SLOTS + SHARD_CANDIDATES
        )
        var m = bitcast[DType.float32](UInt32(mass >> 32))
        var sum = bitcast[DType.float32](UInt32(mass & UInt64(0xFFFFFFFF)))
        if sum > Float32(0):
            total += (
                sum * _shifted_prob[DType.float32, 1](m, Float32(1), z_max)[0]
            )

    # The smallest tau, over the levels of p, at which at most k tokens and
    # at most top_p of the mass remain; the first level if none does.
    var budget = top_p * total
    var kept = 0
    var kept_mass = Float32(0)
    var i = 0
    while i < n:
        var level = p.unsafe_load(i)
        var j = i
        var mass = kept_mass
        while j < n and p.unsafe_load(j) == level:
            mass += p.unsafe_load(j)
            j += 1
        if j > k or mass > budget:
            if kept == 0:
                kept = j
                kept_mass = mass
            break
        kept = j
        kept_mass = mass
        i = j
    if min_p != Float32(0):
        # `kept` ends on a whole level and ties share their p, so ties below
        # the floor go together, as `{p >= tau}` drops them.
        var floor = min_p * p.unsafe_load(0)
        while kept > 1 and p.unsafe_load(kept - 1) < floor:
            kept -= 1
            kept_mass -= p.unsafe_load(kept)

    if total <= Float32(0) or kept_mass <= Float32(0):
        return 0
    _sort_by_id(p, ids, kept)
    var u = philox_uniform(seed, UInt64(b)) * (kept_mass / total)
    var cdf = Float32(0)
    for e in range(kept):
        cdf += p.unsafe_load(e) / total
        if cdf > u:
            return Int64(ids.unsafe_load(e))
    return Int64(ids.unsafe_load(kept - 1))


@inline(.never)
def sample_candidates_kernel(
    out_ids: Pointer[Int64, MutUnsafeAnyOrigin],
    keys: Pointer[UInt64, MutUnsafeAnyOrigin],
    temperature: Pointer[Float32, MutUnsafeAnyOrigin],
    top_k: Pointer[Int64, MutUnsafeAnyOrigin],
    top_p: Pointer[Float32, MutUnsafeAnyOrigin],
    min_p: Pointer[Float32, MutUnsafeAnyOrigin],
    seed: Pointer[UInt64, MutUnsafeAnyOrigin],
    num_ranks: Int,
    rows_per_rank: Int,
    batch: Int,
    cap: Float32,
    num_cores: Int,
):
    """`out_ids[b]` is row `b`'s token; each compute thread of each core
    samples rows `lane`, `lane + lanes`, ..., with its own scratch in VTCM.
    """
    # The row walk reads and writes its scratch many times per candidate, so
    # it lives in VTCM rather than in DDR.
    comptime per_lane = CANDIDATE_MAX_RANKS * SHARD_CANDIDATES
    var vtcm = VTCMAllocator()
    var p_all = vtcm.alloc[Float32, align_of[Float32]()](
        _NUM_COMPUTE_THREADS * per_lane
    )
    var ids_all = vtcm.alloc[Int32, align_of[Int32]()](
        _NUM_COMPUTE_THREADS * per_lane
    )
    var thread = Int(npu_thread_idx())
    if thread >= _NUM_COMPUTE_THREADS:
        return
    var lane = Int(npu_core_idx()) * _NUM_COMPUTE_THREADS + thread
    var lanes = num_cores * _NUM_COMPUTE_THREADS
    var p = p_all.unsafe_offset(thread * per_lane)
    var ids = ids_all.unsafe_offset(thread * per_lane)
    for b in range(lane, batch, lanes):
        out_ids.unsafe_store(
            b,
            _sample_row(
                keys,
                p,
                ids,
                num_ranks,
                rows_per_rank,
                b,
                Float32(1) / max(temperature.unsafe_load(b), Float32(1e-6)),
                Int(top_k.unsafe_load(b)),
                top_p.unsafe_load(b),
                min_p.unsafe_load(b),
                seed.unsafe_load(b),
                cap,
            ),
        )


def sample_candidates_cores(batch: Int) -> Int:
    """The cores `sample_candidates_kernel` launches on for `batch` rows."""
    return min(
        DRAGONFLY_NUM_CORES, ceildiv(max(batch, 1), _NUM_COMPUTE_THREADS)
    )


@extensibility.register("dragonfly.vocab_shard_candidates", DRAGONFLY)
struct VocabShardCandidatesOp:
    """This rank's sampling candidates and mass over its logits shard.

    Operands:
      keys:        (key_rows, 4 * CANDIDATE_SLOTS) fp16, one row of packed
                   uint64s per logits row; `key_rows` is at least the batch.
      logits:      (batch, shard_vocab) fp16, this rank's logits.
      temperature: (batch,) float32.
      vocab_start: vocab index of `logits`' first column.
      softcap:     the final logit softcap, or 0 for none.
    """

    @staticmethod
    def execute_configuration(
        keys: Some[Tensor],
        logits: Some[Tensor],
        temperature: Some[Tensor],
        vocab_start: Int64,
        softcap: Float32,
    ) raises -> LaunchConfig:
        """Returns a launch on a core per row, up to every core.

        Raises:
            If `keys` isn't `[>= batch, 4 * CANDIDATE_SLOTS]`, the batch is 0
            or `temperature` isn't `[batch]`.
        """
        var batch = Int(logits.shape()[0].value())
        if (
            Int(keys.shape()[1].value()) != 4 * CANDIDATE_SLOTS
            or Int(keys.shape()[0].value()) < batch
        ):
            raise Error(
                "dragonfly.vocab_shard_candidates: keys must be [>= batch, 4 *"
                " CANDIDATE_SLOTS]"
            )
        if batch < 1 or Int(temperature.shape()[0].value()) != batch:
            raise Error(
                "dragonfly.vocab_shard_candidates: batch must be at least 1"
                " and match temperature"
            )
        return LaunchConfig(num_cores=min(DRAGONFLY_NUM_CORES, batch))

    @staticmethod
    def execute_device(
        keys: Some[Output & TileTensorable],
        logits: Some[Input & TileTensorable],
        temperature: Some[Input & TileTensorable],
        vocab_start: Int64,
        softcap: Float32,
    ):
        comptime assert (
            type_of(keys).rank == 2
            and type_of(logits).rank == 2
            and type_of(temperature).rank == 1
        ), "dragonfly.vocab_shard_candidates: keys, logits 2D; temperature 1D"
        comptime assert (
            type_of(keys).dtype == DType.float16
            and type_of(logits).dtype == DType.float16
            and type_of(temperature).dtype == DType.float32
        ), "dragonfly.vocab_shard_candidates: fp16 keys and logits"
        var batch = Int(logits.shape()[0].value())
        # TODO(HWB-505): Drop the mutable casts and the unsafe origins once
        # the kernel takes untracked-origin pointers, immutable for inputs.
        vocab_shard_candidates_kernel(
            rebind[Pointer[UInt64, MutUnsafeAnyOrigin]](
                keys.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_bitcast[UInt64]()
                .as_unsafe_any_origin()
            ),
            rebind[Pointer[Float16, MutUnsafeAnyOrigin]](
                logits.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[Pointer[Float32, MutUnsafeAnyOrigin]](
                temperature.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            batch,
            Int(keys.shape()[0].value()),
            Int(logits.shape()[1].value()),
            Int(vocab_start),
            softcap,
            min(DRAGONFLY_NUM_CORES, batch),
        )


@extensibility.register("dragonfly.sample_candidates", DRAGONFLY)
struct SampleCandidatesOp:
    """Each row's sampled token from every rank's
    `dragonfly.vocab_shard_candidates` rows.

    Operands:
      out_ids:     (batch,) int64.
      keys:        (num_ranks * key_rows, 4 * CANDIDATE_SLOTS) fp16, the
                   ranks' rows stacked rank-major, as an allgather along axis
                   0 leaves them.
      temperature, top_p, min_p: (batch,) float32; top_k: (batch,) int64,
                   each at most `CANDIDATE_MAX_TOP_K`; seed: (batch,) uint64.
      num_ranks:   how many ranks' rows `keys` stacks.
      softcap:     the final logit softcap, or 0 for none.
    """

    @staticmethod
    def execute_configuration(
        out_ids: Some[Tensor],
        keys: Some[Tensor],
        temperature: Some[Tensor],
        top_k: Some[Tensor],
        top_p: Some[Tensor],
        min_p: Some[Tensor],
        seed: Some[Tensor],
        num_ranks: Int64,
        softcap: Float32,
    ) raises -> LaunchConfig:
        """Returns a launch on enough cores for a thread per row.

        Raises:
            If `num_ranks` isn't in `[1, CANDIDATE_MAX_RANKS]`, `keys` isn't
            `[num_ranks * n, 4 * CANDIDATE_SLOTS]` with `n` at least the
            batch, or the batch is 0.
        """
        var batch = Int(out_ids.shape()[0].value())
        var rows = Int(keys.shape()[0].value())
        var ranks = Int(num_ranks)
        if (
            ranks < 1
            or ranks > CANDIDATE_MAX_RANKS
            or rows % ranks != 0
            or Int(keys.shape()[1].value()) != 4 * CANDIDATE_SLOTS
        ):
            raise Error(
                "dragonfly.sample_candidates: keys must be [num_ranks * rows,"
                " 4 * CANDIDATE_SLOTS] over at most CANDIDATE_MAX_RANKS ranks"
            )
        if batch < 1 or batch > rows // ranks:
            raise Error(
                "dragonfly.sample_candidates: batch exceeds a rank's rows"
            )
        return LaunchConfig(num_cores=sample_candidates_cores(batch))

    @staticmethod
    def execute_device(
        out_ids: Some[Output & TileTensorable],
        keys: Some[Input & TileTensorable],
        temperature: Some[Input & TileTensorable],
        top_k: Some[Input & TileTensorable],
        top_p: Some[Input & TileTensorable],
        min_p: Some[Input & TileTensorable],
        seed: Some[Input & TileTensorable],
        num_ranks: Int64,
        softcap: Float32,
    ):
        comptime assert (
            type_of(out_ids).dtype == DType.int64
            and type_of(keys).dtype == DType.float16
            and type_of(temperature).dtype == DType.float32
            and type_of(top_k).dtype == DType.int64
            and type_of(top_p).dtype == DType.float32
            and type_of(min_p).dtype == DType.float32
            and type_of(seed).dtype == DType.uint64
        ), "dragonfly.sample_candidates: unexpected operand dtypes"
        var batch = Int(out_ids.shape()[0].value())
        var ranks = Int(num_ranks)
        # TODO(HWB-505): Drop the mutable casts and the unsafe origins once
        # the kernel takes untracked-origin pointers, immutable for inputs.
        sample_candidates_kernel(
            rebind[Pointer[Int64, MutUnsafeAnyOrigin]](
                out_ids.to_tile_tensor().unsafe_ptr().as_unsafe_any_origin()
            ),
            rebind[Pointer[UInt64, MutUnsafeAnyOrigin]](
                keys.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[UInt64]()
                .as_unsafe_any_origin()
            ),
            rebind[Pointer[Float32, MutUnsafeAnyOrigin]](
                temperature.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[Pointer[Int64, MutUnsafeAnyOrigin]](
                top_k.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[Pointer[Float32, MutUnsafeAnyOrigin]](
                top_p.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[Pointer[Float32, MutUnsafeAnyOrigin]](
                min_p.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            rebind[Pointer[UInt64, MutUnsafeAnyOrigin]](
                seed.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            ranks,
            Int(keys.shape()[0].value()) // ranks,
            batch,
            softcap,
            sample_candidates_cores(batch),
        )
