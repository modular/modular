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
"""Dragonfly on-device token sampler — `sampler.fused_token_sampling`.

QAIC (AI100, 16 NSP cores) override of the MAX fused-sampling op so the
sampler graph compiles and runs on the NPU and `--sample-on-host` can be
dropped. The upstream GPU op (`kernels.mojo:1831`) instantiates GPU-only
branches and fails to compile for the NPU; this fresh registration compiles
ONLY the branches we write.

The `max_k == 1` fast path computes the **argmax** of each logits row (greedy),
mirroring the upstream op (`kernels.mojo:1859`). Argmax uses the packed-key
trick: each logit is mapped to a monotone uint32 (`monotone_float_bits`) so an
integer max preserves float ordering, then packed as
`(key << 32) | (0xFFFFFFFF - idx)`. A single unsigned-integer max over the
packed values therefore carries both the winning value and its index, and ties
resolve to the smallest index (matching numpy/torch argmax). Per-core partial
maxes land in host-allocated DDR scratch (VTCM is per-core and reset each
kernel — never use it for cross-NSP state), fenced by `global_barrier[num_cores]()`;
NSP0 folds the partials and writes the token.

The general path (`max_k > 1`) reproduces the GPU `_topk_topp_sampling_fi`
result without a sort, in steps A-D (each a separate `@inline(.never)` device fn with
`global_barrier[num_cores]()` between — inlining the chain hangs the JIT):

- A: temperature row-max. `inv_t = 1 / max(temperature[b], 1e-6)`; each core
  reduces `max(logit * inv_t)` over its slice; cross-NSP fold -> `row_max`.
- B: exp-sum. `p_i = exp_approx(logit_i * inv_t - row_max)` (skip -inf lanes);
  cross-NSP fold -> `total_sum`. `max_prob` (= exp of the row max term) folded too.
- C: threshold search over `[0, max_prob]` by **k-ary (multi-pivot) bisection**.
  Each of `_DEFAULT_BISECT_ITERS` passes places `M = _DEFAULT_NUM_PIVOTS` ordered
  pivots `tau_j = lo + (hi-lo)*(j+1)/(M+1)` (j=0..M-1) and, in ONE vocab pass,
  counts `cnt_j = #{p_i >= tau_j}` and `mass_j = sum_{p_i>=tau_j} p_i` for all M
  (M compares/element; cross-NSP fold). `accept(tau_j) = (cnt_j <= K) AND
  (mass_j <= top_p*total_sum)` (inclusive, matching `topk_fi.mojo:1250`) is
  monotone increasing in j (higher tau -> smaller set -> more likely accepted).
  `hi` moves to the smallest accepted pivot and `lo` to the largest rejected
  one, so `[lo,hi]` narrows by `(M+1)x` per pass for the SAME 2 cross-NSP
  barriers -- and each pass is barrier-bound (the 2 `global_barrier` + serial
  NSP0 fold dominate a pass; the per-element compares are ~free), so cutting the
  pass count is the win. This drops the pass (barrier) count from `~12` to
  `ceil(12/log2(M+1))`. `hi` converges to
  `tau*` from above and stays the smallest-known accepted threshold (subset
  guarantee). Greedy-equivalence (T->0) is pass-count-independent: no pivot is
  ever accepted, so `hi` stays at `max_prob` and the kept set is the argmax
  lane. The pass count is tuned only for the T=1 distribution (TV-distance bar
  in `test_device_distribution`). M=1 recovers the plain single-pivot bisection.
- C': min_p. `min_p[b] == 0 -> skip`; else `tau* = max(tau*, min_p[b]*max_prob)`.
  The final count/mass pass at `tau*` (`_step_c_gather`) also *gathers* each
  lane's kept `(idx, prob)` into its own segment of a DDR buffer — the accept
  rule bounds the kept set to `<= K` entries, so Step D need not rescan the vocab.
- D: Philox-10 categorical draw (NSP0). `u = step_uniform(seed[b], offset=b)[0] *
  (kept_mass / total_sum)`; walk the *gathered kept set* (`<= K` entries)
  accumulating `cdf += prob_i / total_sum`; emit the first idx with inclusive
  `cdf > u`, falling back to the last gathered idx. A categorical draw is
  order-independent, so the unsorted gathered order is correct. If any lane's
  kept count exceeds the per-lane cap (only for very large top_k) the original
  full-vocab serial walk is taken as a fallback. All accumulation in f32.

All-(-inf)/`total_sum == 0` row falls back to argmax (no div-by-zero). The draw
consumes RNG differently than the GPU rejection loop, so M1 is NOT token-stream
identical to the GPU op — the bar is greedy-equivalence at T->0 + a distribution
(TV-distance) check at T=1 (see `internal-docs/...-topk-design.md`).
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from std.collections import Array
from max.gpu.host import DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator
from std.memory import bitcast
from std.sys import simd_width_of

from qaic_max import NPUExecutionConfiguration

from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
)

from ._device import DRAGONFLY
from .softmax.exp import exp_approx
from .utils import global_barrier, DRAGONFLY_NUM_CORES
from std.math import ceildiv


# ===-----------------------------------------------------------------------===#
# Configuration
# ===-----------------------------------------------------------------------===#

# HVX compute threads per NSP.
comptime _NUM_COMPUTE_THREADS: Int = num_hvx_threads()

# HVX vector width in f32 elements.
comptime _W: Int = simd_width_of[
    DType.float32, target=default_qaic_accelerator()
]()

# Sentinel packed key for "no candidate": key 0 (smallest monotone key) with
# index field all-ones (largest sentinel index). A real candidate always beats
# it because real keys are computed from finite logits.
comptime _PACKED_EMPTY: UInt64 = 0


# ===-----------------------------------------------------------------------===#
# Per-thread work partitioning
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _work_split(thread: UInt32, start: Int, size: Int) -> Tuple[Int, Int, Int]:
    """The slice of `[start, start + size)` owned by `thread`, as
    `(begin, vec_end, end)`.
    """
    var t = Int(thread)
    var begin = start + (size * t) // _NUM_COMPUTE_THREADS
    var end = start + (size * (t + 1)) // _NUM_COMPUTE_THREADS
    var vec_end = begin + ((end - begin) // _W) * _W
    return (begin, vec_end, end)


# ===-----------------------------------------------------------------------===#
# Packed-key helpers (argmax via integer max)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _monotone_bits[dtype: DType](x: Scalar[dtype]) -> UInt32:
    """Maps a float to a uint32 whose unsigned order matches float order.

    IEEE-754: flip all bits for negatives, set the sign bit for non-negatives.
    NaN is not expected here (the M0 argmax row is finite); a NaN would map to
    a very large key and could win, which is acceptable for the greedy proof.

    Parameters:
        dtype: Float element type of the logits (fp16 or fp32).

    Args:
        x: The scalar logit value.

    Returns:
        A uint32 key that is monotonically increasing in `x`.
    """
    var bits = bitcast[.uint32](x.cast[.float32]())
    # Arithmetic shift of the sign bit: 0xFFFFFFFF if negative, else 0.
    var sign_mask = UInt32(Int32(bitcast[.int32](bits)) >> 31)
    return bits ^ (sign_mask | UInt32(0x80000000))


@inline(.always)
def _monotone_bits_vec[
    dtype: DType, width: Int
](x: SIMD[dtype, width]) -> SIMD[DType.uint32, width]:
    """`_monotone_bits` lane-wise."""
    # TODO(HWB-1294): For an fp16 input, the vector cast can give fp32 bits
    # one above the scalar cast's (30.0 gives 0x41F00001), so the key is one
    # above `_monotone_bits`'s. A tie between a vector loop and a scalar tail
    # then goes to the vector element, also when its index is larger. Make the
    # two keys equal.
    var bits = bitcast[.uint32](x.cast[.float32]())
    var sign_mask = bitcast[.uint32](bitcast[.int32](bits) >> 31)
    return bits ^ (sign_mask | SIMD[DType.uint32, width](0x80000000))


@inline(.always)
def _pack(key: UInt32, idx: Int) -> UInt64:
    """Packs (monotone key, index) so an unsigned max wins on value then
    smallest index. Index occupies the low 32 bits inverted, so larger packed
    => larger key, and on equal keys larger packed => smaller index."""
    var inv_idx = UInt32(0xFFFFFFFF) - UInt32(idx)
    return (UInt64(key) << 32) | UInt64(inv_idx)


@inline(.always)
def _unpack_idx(packed: UInt64) -> Int:
    var inv_idx = UInt32(packed & UInt64(0xFFFFFFFF))
    return Int(UInt32(0xFFFFFFFF) - inv_idx)


# ===-----------------------------------------------------------------------===#
# Device-side kernel (M0: argmax)
# ===-----------------------------------------------------------------------===#


# The two scans stay out of line, as the sampler steps below do: written
# inline in the kernel, the same vector loops hang its f32 instantiation.


@inline(.never)
def _max_key[
    dtype: DType
](
    row: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    start: Int,
    vec_end: Int,
    end: Int,
) -> UInt32:
    """The largest monotone key in `row[start:end]`."""
    var vkeys = SIMD[DType.uint32, _W](0)
    var i = start
    while i < vec_end:
        vkeys = max(vkeys, _monotone_bits_vec(row.unsafe_load[width=_W](i)))
        i += _W
    var key = vkeys.reduce_max()
    while i < end:
        key = max(key, _monotone_bits[dtype](row.unsafe_offset(i)[]))
        i += 1
    return key


@inline(.never)
def _first_with_key[
    dtype: DType
](
    row: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    start: Int,
    vec_end: Int,
    end: Int,
    key: UInt32,
) -> Int:
    """The smallest index in `row[start:end]` whose monotone key is `key`."""
    var i = start
    while i < vec_end:
        var hit = _monotone_bits_vec(row.unsafe_load[width=_W](i)).eq(key)
        if hit.reduce_or():
            for lane in range(_W):
                if hit[lane]:
                    return i + lane
        i += _W
    while i < end:
        if _monotone_bits[dtype](row.unsafe_offset(i)[]) == key:
            return i
        i += 1
    return end


@inline(.never)
def fused_token_sampling_argmax_kernel[
    dtype: DType, //, num_cores: Int
](
    out_idxs: Pointer[Int64, MutUnsafeAnyOrigin],
    logits: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ddr_scratch: Pointer[UInt64, MutUnsafeAnyOrigin],
    batch: Int,
    vocab: Int,
):
    """Per-row argmax over `[batch, vocab]` logits, written to `out_idxs[b]`.

    Each NSP core scans a contiguous column slice of the row with its compute
    threads, reduces to a single packed key in DDR scratch, then NSP0 folds the
    `num_cores` partials and emits the int64 token. One row at a time (M0).
    """
    var core = Int(npu_core_idx())
    var thread = UInt32(npu_thread_idx())

    # Partition the `vocab` columns across cores; within a core, across the
    # HVX compute threads. Threads past `_NUM_COMPUTE_THREADS` do no scan.
    var cols_per_core = ceildiv(vocab, num_cores)
    var core_start = core * cols_per_core
    var core_end = core_start + cols_per_core
    if core_end > vocab:
        core_end = vocab

    for b in range(batch):
        var row = logits.unsafe_offset(b * vocab)

        # Per-thread scan over a contiguous sub-slice of this core's column
        # range, so each thread walks unit-stride memory: the largest monotone
        # key, then the first index holding it, which is the same (largest
        # key, smallest index) the packed-key compare picks.
        var best = _PACKED_EMPTY
        if thread < UInt32(_NUM_COMPUTE_THREADS) and core_start < core_end:
            var start, vec_end, end = _work_split(
                thread, core_start, core_end - core_start
            )
            if start < end:
                var key = _max_key[dtype](row, start, vec_end, end)
                best = _pack(
                    key, _first_with_key[dtype](row, start, vec_end, end, key)
                )

        # Stage each compute thread's partial in its own DDR slot: thread `t`
        # of core `c` owns slot `c * _NUM_COMPUTE_THREADS + t`, so every slot
        # is written (threads past `_NUM_COMPUTE_THREADS` have none).
        # Barrier so all writes are globally visible, then NSP0 folds every slot.
        var slot = core * _NUM_COMPUTE_THREADS
        if thread < UInt32(_NUM_COMPUTE_THREADS):
            ddr_scratch.unsafe_offset(slot + Int(thread))[] = best

        global_barrier[num_cores]()

        if core == 0 and thread == 0:
            var folded = _PACKED_EMPTY
            for s in range(_lanes(num_cores)):
                var v = ddr_scratch.unsafe_offset(s)[]
                if v > folded:
                    folded = v
            out_idxs.unsafe_offset(b)[] = Int64(_unpack_idx(folded))

        global_barrier[num_cores]()


# ===-----------------------------------------------------------------------===#
# Host wrapper
# ===-----------------------------------------------------------------------===#


def fused_token_sampling_argmax[
    dtype: DType, //, num_cores: Int
](
    out_idxs: Pointer[Int64, MutUnsafeAnyOrigin],
    logits: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    batch: Int,
    vocab: Int,
    ctx: DeviceContext,
) raises:
    """Host wrapper: allocate DDR scratch, compile + enqueue the argmax kernel.
    """
    # Cross-NSP reduction scratch: one partial per compute thread per core.
    var ddr_scratch = ctx.enqueue_create_buffer[.uint64](_lanes(num_cores))

    comptime func = fused_token_sampling_argmax_kernel[dtype=dtype, num_cores]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        out_idxs,
        logits,
        ddr_scratch.unsafe_ptr().as_unsafe_any_origin(),
        batch,
        vocab,
    )

    _ = ddr_scratch


# ===-----------------------------------------------------------------------===#
# Philox-10 RNG (device port of std/random/philox.mojo)
# ===-----------------------------------------------------------------------===#
#
# Matches `Random(seed=seed[b], offset=b).step_uniform()[0]` from the GPU op:
#   key     = (seed_lo, seed_hi)
#   counter = (offset_lo, offset_hi, subsequence=0, 0)  ; offset = b, subseq = 0
#   10 rounds; step_uniform = (raw[0] & 0x7FFFFFFF) * 4.6566127342e-10.
# We only need lane 0 of the 4-wide output (topk_fi draws `step_uniform()[0]`).
# `mulwide` is ported as plain UInt64 math (no NVIDIA/AMD intrinsic on NPU).

comptime _PHILOX_K0: UInt32 = 0x9E3779B9
comptime _PHILOX_K1: UInt32 = 0xBB67AE85
comptime _PHILOX_SA: UInt32 = 0xD2511F53
comptime _PHILOX_SB: UInt32 = 0xCD9E8D57
comptime _PHILOX_SCALE: Float32 = 4.6566127342e-10


@inline(.always)
def _philox_single_round(
    counter: SIMD[.uint32, 4], key: SIMD[.uint32, 2]
) -> SIMD[.uint32, 4]:
    """One Philox mixing round; mirrors stdlib `_single_round` lane order.

    `mulwide` is ported as UInt64 math (no NVIDIA/AMD intrinsic on the NPU):
    lo = `prod & 0xFFFFFFFF`, hi = `prod >> 32`.
    """
    var prod0 = UInt64(_PHILOX_SA) * UInt64(counter[0])
    var prod1 = UInt64(_PHILOX_SB) * UInt64(counter[2])
    var lo0 = UInt32(prod0 & UInt64(0xFFFFFFFF))
    var hi0 = UInt32(prod0 >> 32)
    var lo1 = UInt32(prod1 & UInt64(0xFFFFFFFF))
    var hi1 = UInt32(prod1 >> 32)
    return SIMD[.uint32, 4](
        hi1 ^ counter[1] ^ key[0],
        lo1,
        hi0 ^ counter[3] ^ key[1],
        lo0,
    )


@inline(.always)
def philox_uniform(seed: UInt64, offset: UInt64) -> Float32:
    """Returns lane 0 of `Random(seed, offset=offset).step_uniform()`.

    A counter-based Philox-10 draw matching the GPU sampler's RNG so the
    distribution (not the exact stream) lines up with the reference.

    Args:
        seed: The per-row seed (`seed[b]`).
        offset: The per-row counter offset (`b`).

    Returns:
        A float32 uniform in `[0, 1)`.
    """
    var key = SIMD[.uint32, 2](
        UInt32(seed & UInt64(0xFFFFFFFF)), UInt32(seed >> 32)
    )
    # counter = (offset_lo, offset_hi, subsequence=0, 0).
    var counter = SIMD[.uint32, 4](
        UInt32(offset & UInt64(0xFFFFFFFF)), UInt32(offset >> 32), 0, 0
    )
    var k_bump = SIMD[.uint32, 2](_PHILOX_K0, _PHILOX_K1)

    # rounds - 1 mixing rounds with key bump, then a final round.
    comptime for _r in range(9):
        counter = _philox_single_round(counter, key)
        key += k_bump
    counter = _philox_single_round(counter, key)

    # step_uniform lane 0.
    return Float32(counter[0] & UInt32(0x7FFFFFFF)) * _PHILOX_SCALE


# ===-----------------------------------------------------------------------===#
# General path (max_k > 1): temperature softmax -> bisection -> min_p -> draw
# ===-----------------------------------------------------------------------===#
#
# DDR scratch layout (f32 view, per kernel; reused across rows). Each reduction
# stages one partial per (core, thread) = L = T*C slots, NSP0 folds them under
# the barrier (threads share no slot -> no atomics). With T =
# _NUM_COMPUTE_THREADS, C = num_cores and P = _MAX_PIVOTS (the k-ary pivot
# count the layout is sized for; the kernel runs num_pivots <= P):
#   A partials     [0        .. L  )       slice max of logit*inv_t (reused for
#                                          max_prob partials in step B)
#   B partials     [L        .. 2L )       slice exp-sum
#   count partials [2L       .. 2L+LP)     pivot j #{p_i>=tau_j} (f32) at 2L+j*L
#   mass partials  [2L+LP    .. 2L+2LP)    pivot j sum_{p_i>=tau_j} at 2L+LP+j*L
#   scalars        [2L+2LP + {row_max, total_sum, max_prob, tau_star, kept_mass,
#                             lo, hi}]
# k-ary bisection needs P count-blocks + P mass-blocks; the final tau* pass
# (_step_c_gather) and Step D use only pivot slot 0 (count [2L..), mass
# [2L+LP..)).

comptime _SCALAR_ROW_MAX: Int = 0
comptime _SCALAR_TOTAL_SUM: Int = 1
comptime _SCALAR_MAX_PROB: Int = 2
comptime _SCALAR_TAU_STAR: Int = 3
comptime _SCALAR_KEPT_MASS: Int = 4
# k-ary bisection broadcasts the narrowed interval [lo, hi] each pass: NSP0 folds
# the M pivots, writes the new lo/hi here, and all cores read them after the
# barrier (the pivots themselves are re-derived identically on every core).
comptime _SCALAR_LO: Int = 5
comptime _SCALAR_HI: Int = 6
comptime _NUM_SCALARS: Int = 7

comptime _NEG_INF_F32: Float32 = -3.4e38

# `exp_approx_fp32` returns -inf (not 0) for inputs below ~-88 — the bit-manip
# exponent assembly underflows the f32 subnormal boundary. At T->0 the shifted
# logit `z = logit*inv_t - row_max` for non-max lanes is hugely negative, so we
# clamp z to this finite floor: exp(-80) ~ 1.8e-35 is effectively 0 and never
# poisons the cross-NSP sum. WITHOUT this, total_sum becomes -inf and the draw
# always falls back to token 0 (greedy-equivalence fails). See the exp probe in
# test_fused_token_sampling.
comptime _Z_FLOOR: Float32 = -80.0

# k-ary bisection pivot count M. Each pass narrows [lo, hi] by (M+1)x for a
# fixed 2 cross-NSP barriers, so more pivots means fewer (barrier-bound) passes.
# `_MAX_PIVOTS` sizes the scratch layout (count/mass blocks); the kernel's
# `num_pivots` comptime param picks the actual M <= _MAX_PIVOTS. A pass is
# barrier-bound (2 cross-NSP barriers + serial NSP0 fold), so its cost is nearly
# flat in M -- adding pivots inflates it only marginally (the per-element
# compares stay ~free) while cutting the pass count. Swept on-device (see the
# bench): M=7 (÷8/pass) reaches the former 2^-12 precision in exactly 4 passes
# (8^4 = 4096 = 2^12) and gives the lowest general-path latency (roughly halved
# vs the single-pivot bisection at matched precision).
comptime _MAX_PIVOTS: Int = 8
comptime _DEFAULT_NUM_PIVOTS: Int = 7

# Number of k-ary passes for the tau* threshold search. Precision after N passes
# is initial_span / (M+1)^N, so matching the former 2^-12 single-pivot precision
# needs `ceil(12 / log2(M+1))` passes: M=7 -> 4 (8^4 = 2^12 exactly), preserving
# the committed precision contract while cutting the barrier count from 12 to 4.
# Greedy-equivalence (T->0) is pass-count-independent (no pivot is ever accepted,
# hi stays at max_prob), so this is tuned only for the T=1 distribution: swept
# on-device against `test_device_distribution` (TV-distance bar 0.12) at
# vocab=128 AND cross-checked against the single-pivot bi=12 kept-set/tau*/draw
# on the production shape (M=1 with 12 passes reproduces the former bisection
# exactly; the whole (M,iters) sweep held TV=0.045 and the identical kept set).
# The general-path host wrapper and the unit test both read this constant so
# they never drift.
comptime _DEFAULT_BISECT_ITERS: Int = 4

# Per-lane capacity of the Step-D gather buffers. The accept rule bounds the
# kept set to `cnt <= K` entries total (K = 64 for gemma-4), so no single lane
# can hold more than the total kept count; a lane that would overflow (only for
# top_k above this cap) trips the full-vocab fallback in `_step_d_draw`.
# 3 KiB of DDR per lane.
comptime _STEP_D_GATHER_CAP: Int = 256


@inline(.always)
def _shifted_prob[
    dtype: DType, width: Int
](logit: SIMD[dtype, width], inv_t: Float32, row_max: Float32) -> SIMD[
    DType.float32, width
]:
    """Returns `exp_approx(logit*inv_t - row_max)` with a finite low clamp.

    Clamps the shifted logit at `_Z_FLOOR` (returning 0) so very negative lanes
    contribute ~0 rather than the -inf `exp_approx_fp32` produces below ~-88.
    The shifted logit is <= 0 up to f32 rounding since `row_max` is the per-row
    max of `logit*inv_t`.
    """
    var floor = SIMD[.float32, width](_Z_FLOOR)
    var z = logit.cast[.float32]() * inv_t - row_max
    var p = exp_approx(max(z, floor))
    return z.lt(floor).select(SIMD[.float32, width](0), p)


@inline(.always)
def _lanes(num_cores: Int) -> Int:
    """Returns the partials one reduction stages: one per compute thread of
    each core."""
    return num_cores * _NUM_COMPUTE_THREADS


@inline(.always)
def _cnt_base(num_cores: Int) -> Int:
    """Returns the base of the per-pivot count-partial block (pivot j at
    `+ j * _lanes(num_cores)`)."""
    return 2 * _lanes(num_cores)


@inline(.always)
def _mass_base(num_cores: Int) -> Int:
    """Returns the base of the per-pivot mass-partial block (pivot j at
    `+ j * _lanes(num_cores)`)."""
    return (2 + _MAX_PIVOTS) * _lanes(num_cores)


@inline(.always)
def _scalar_base(num_cores: Int) -> Int:
    return (2 + 2 * _MAX_PIVOTS) * _lanes(num_cores)


@inline(.never)
def _step_a_row_max[
    dtype: DType, //, num_cores: Int
](
    logits: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch: Pointer[Float32, MutUnsafeAnyOrigin],
    inv_t: Float32,
    core: Int,
    thread: UInt32,
    row_start: Int,
    row_end: Int,
):
    """Step A: per-(core,thread) max of `logit*inv_t`, into A partial slots."""
    var local = _NEG_INF_F32
    if thread < UInt32(_NUM_COMPUTE_THREADS) and row_start < row_end:
        var i, vec_end, thread_end = _work_split(
            thread, row_start, row_end - row_start
        )

        var vmax = SIMD[.float32, _W](_NEG_INF_F32)
        while i < vec_end:
            vmax = max(
                vmax, logits.unsafe_load[width=_W](i).cast[.float32]() * inv_t
            )
            i += _W
        local = vmax.reduce_max()

        while i < thread_end:
            var v = Float32(logits.unsafe_offset(i)[]) * inv_t
            if v > local:
                local = v
            i += 1

    # One slot per compute thread of each core; NSP0 folds them all after the
    # barrier. Threads share no slot, so no atomics needed.
    if thread < UInt32(_NUM_COMPUTE_THREADS):
        scratch.unsafe_offset(
            core * _NUM_COMPUTE_THREADS + Int(thread)
        )[] = local


@inline(.never)
def _step_b_exp_sum[
    dtype: DType, //, num_cores: Int
](
    logits: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch: Pointer[Float32, MutUnsafeAnyOrigin],
    inv_t: Float32,
    row_max: Float32,
    core: Int,
    thread: UInt32,
    row_start: Int,
    row_end: Int,
):
    """Step B: per-core exp-sum AND per-core max prob.

    `max_prob` is the largest *approximated* un-normalized prob (= `exp_approx`
    of the row-max term, which is ~1.0 but NOT exactly 1.0 due to the polynomial
    approximation + f32 rounding of `logit*inv_t - row_max`). Bisecting over the
    true achievable max (not a hardcoded 1.0) is what makes T->0 keep the argmax
    lane — otherwise tau* can exceed every lane's p and the kept set is empty.
    """
    var local = Float32(0)
    var local_max_p = Float32(0)
    if thread < UInt32(_NUM_COMPUTE_THREADS) and row_start < row_end:
        var i, vec_end, thread_end = _work_split(
            thread, row_start, row_end - row_start
        )

        var vsum = SIMD[.float32, _W](0)
        var vmax_p = SIMD[.float32, _W](0)
        while i < vec_end:
            var p = _shifted_prob(
                logits.unsafe_load[width=_W](i), inv_t, row_max
            )
            vsum += p
            vmax_p = max(vmax_p, p)
            i += _W
        local = vsum.reduce_add()
        local_max_p = vmax_p.reduce_max()

        while i < thread_end:
            var p = _shifted_prob[width=1](
                logits.unsafe_offset(i)[], inv_t, row_max
            )
            local += p
            if p > local_max_p:
                local_max_p = p
            i += 1

    if thread < UInt32(_NUM_COMPUTE_THREADS):
        scratch.unsafe_offset(
            _lanes(num_cores) + core * _NUM_COMPUTE_THREADS + Int(thread)
        )[] = local
        # max-p partials reuse the A-partial region (row_max already folded).
        scratch.unsafe_offset(
            core * _NUM_COMPUTE_THREADS + Int(thread)
        )[] = local_max_p


@inline(.always)
def _kary_pivot(lo: Float32, span: Float32, k: Int, num_pivots: Int) -> Float32:
    """The k-th k-ary pivot in `[lo, lo+span]`: `lo + span*k/(M+1)`, k=1..M.

    Used by BOTH `_step_c_count_mass_kary` (to place the tested pivots) and the
    NSP0 fold (to reconstruct the accepted/rejected bounds), so the two sites are
    bit-identical by construction. If the fold recomputed the bound with a
    different op order (e.g. `lo + (span/(M+1))*k`) it could land <=1 ULP below
    the pivot that was actually tested-and-accepted, letting the final `tau_star`
    admit one extra token past the verified `cnt <= k`. Keeping one helper closes
    that gap.
    """
    return lo + span * (Float32(k) / Float32(num_pivots + 1))


@inline(.never)
def _step_c_count_mass_kary[
    dtype: DType, //, num_cores: Int, num_pivots: Int
](
    logits: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch: Pointer[Float32, MutUnsafeAnyOrigin],
    inv_t: Float32,
    row_max: Float32,
    lo: Float32,
    hi: Float32,
    core: Int,
    thread: UInt32,
    row_start: Int,
    row_end: Int,
):
    """Step C candidate (k-ary): per-core `cnt_j`/`mass_j` for M ordered pivots.

    The `M = num_pivots` pivots split `[lo, hi]` uniformly — `tau_j = lo +
    (hi-lo)*(j+1)/(M+1)`, j=0..M-1, ascending — so every core derives them
    identically from `lo`/`hi` and only `lo`/`hi` need broadcasting. ONE vocab
    pass accumulates all M `(cnt_j, mass_j)` partials (M compares/element; the
    arithmetic is ~free next to the 2 cross-NSP barriers a pass costs). Pivot j's
    partials land per lane in count block `[_cnt_base + j*L ..]` and mass block
    `[_mass_base + j*L ..]` (threads share no slot -> no atomics). M=1 is the
    plain single-pivot midpoint bisection.
    """
    var span = hi - lo
    var taus = Array[Float32, num_pivots](fill=Float32(0))
    comptime for j in range(num_pivots):
        taus[j] = _kary_pivot(lo, span, j + 1, num_pivots)

    var cnts = Array[Float32, num_pivots](fill=Float32(0))
    var masses = Array[Float32, num_pivots](fill=Float32(0))
    if thread < UInt32(_NUM_COMPUTE_THREADS) and row_start < row_end:
        var i, vec_end, thread_end = _work_split(
            thread, row_start, row_end - row_start
        )

        var tau_vecs = Array[SIMD[.float32, _W], num_pivots](
            fill=SIMD[.float32, _W](0)
        )
        var cnt_acc = Array[SIMD[.float32, _W], num_pivots](
            fill=SIMD[.float32, _W](0)
        )
        var mass_acc = Array[SIMD[.float32, _W], num_pivots](
            fill=SIMD[.float32, _W](0)
        )
        comptime for j in range(num_pivots):
            tau_vecs[j] = SIMD[.float32, _W](taus[j])

        var ones = SIMD[.float32, _W](1)
        var zeros = SIMD[.float32, _W](0)
        while i < vec_end:
            var pv = _shifted_prob(
                logits.unsafe_load[width=_W](i), inv_t, row_max
            )
            comptime for j in range(num_pivots):
                var m = pv.ge(tau_vecs[j])
                cnt_acc[j] += m.select(ones, zeros)
                mass_acc[j] += m.select(pv, zeros)
            i += _W
        comptime for j in range(num_pivots):
            cnts[j] = cnt_acc[j].reduce_add()
            masses[j] = mass_acc[j].reduce_add()

        while i < thread_end:
            var pval = _shifted_prob[width=1](
                logits.unsafe_offset(i)[], inv_t, row_max
            )
            comptime for j in range(num_pivots):
                if pval >= taus[j]:
                    cnts[j] += Float32(1)
                    masses[j] += pval
            i += 1

    # Pivot j: count block at [_cnt_base + j*L ..], mass block at
    # [_mass_base + j*L ..]; one slot per (core, thread) lane.
    if thread < UInt32(_NUM_COMPUTE_THREADS):
        var lane = core * _NUM_COMPUTE_THREADS + Int(thread)
        var cnt_base = _cnt_base(num_cores)
        var mass_base = _mass_base(num_cores)
        var stride = _lanes(num_cores)
        comptime for j in range(num_pivots):
            scratch.unsafe_offset(cnt_base + j * stride + lane)[] = cnts[j]
            scratch.unsafe_offset(mass_base + j * stride + lane)[] = masses[j]


@inline(.never)
def _step_c_gather[
    dtype: DType, //, num_cores: Int
](
    logits: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch: Pointer[Float32, MutUnsafeAnyOrigin],
    gather_idx: Pointer[Int64, MutUnsafeAnyOrigin],
    gather_prob: Pointer[Float32, MutUnsafeAnyOrigin],
    inv_t: Float32,
    row_max: Float32,
    tau: Float32,
    core: Int,
    thread: UInt32,
    row_start: Int,
    row_end: Int,
):
    """Final tau* pass: per-core `cnt`/`mass` of `{p_i >= tau}` AND per-lane
    gather of the kept `(idx, prob)` pairs for Step D.

    Identical count/mass bookkeeping to a single `_step_c_count_mass_kary` pivot
    (writing pivot slot 0's count/mass blocks), plus each compute lane appends
    its kept entries to its own segment `[lane*CAP, (lane+1)*CAP)` of the gather
    buffers, where `lane = core * _NUM_COMPUTE_THREADS + thread`. Per-lane
    segments mean no cross-lane contention. Gathering stops at CAP (the true
    `cnt` is still recorded in the count-partial slot), and Step D falls back
    to a full-vocab walk if any lane's `cnt` exceeds CAP.
    """
    var cnt = Float32(0)
    var mass = Float32(0)
    var base = (core * _NUM_COMPUTE_THREADS + Int(thread)) * _STEP_D_GATHER_CAP
    var written = 0
    if thread < UInt32(_NUM_COMPUTE_THREADS) and row_start < row_end:
        var i, vec_end, thread_end = _work_split(
            thread, row_start, row_end - row_start
        )

        var tau_vec = SIMD[.float32, _W](tau)
        var ones = SIMD[.float32, _W](1)
        var zeros = SIMD[.float32, _W](0)
        var cnt_acc = SIMD[.float32, _W](0)
        var mass_acc = SIMD[.float32, _W](0)
        while i < vec_end:
            var pv = _shifted_prob(
                logits.unsafe_load[width=_W](i), inv_t, row_max
            )
            var m = pv.ge(tau_vec)
            cnt_acc += m.select(ones, zeros)
            mass_acc += m.select(pv, zeros)
            if m.reduce_or():
                comptime for l in range(_W):
                    if m[l] and written < _STEP_D_GATHER_CAP:
                        gather_idx.unsafe_offset(base + written)[] = Int64(
                            i + l
                        )
                        gather_prob.unsafe_offset(base + written)[] = pv[l]
                        written += 1
            i += _W
        cnt = cnt_acc.reduce_add()
        mass = mass_acc.reduce_add()

        while i < thread_end:
            var p = _shifted_prob[width=1](
                logits.unsafe_offset(i)[], inv_t, row_max
            )
            if p >= tau:
                cnt += Float32(1)
                mass += p
                if written < _STEP_D_GATHER_CAP:
                    gather_idx.unsafe_offset(base + written)[] = Int64(i)
                    gather_prob.unsafe_offset(base + written)[] = p
                    written += 1
            i += 1

    # Pivot slot 0: count at [_cnt_base ..], mass at [_mass_base ..].
    if thread < UInt32(_NUM_COMPUTE_THREADS):
        var lane = core * _NUM_COMPUTE_THREADS + Int(thread)
        scratch.unsafe_offset(_cnt_base(num_cores) + lane)[] = cnt
        scratch.unsafe_offset(_mass_base(num_cores) + lane)[] = mass


@inline(.never)
def _step_d_draw[
    dtype: DType, //, num_cores: Int
](
    logits: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    out_idxs: Pointer[Int64, MutUnsafeAnyOrigin],
    scratch: Pointer[Float32, MutUnsafeAnyOrigin],
    gather_idx: Pointer[Int64, MutUnsafeAnyOrigin],
    gather_prob: Pointer[Float32, MutUnsafeAnyOrigin],
    inv_t: Float32,
    seed: UInt64,
    b: Int,
    core: Int,
    thread: UInt32,
    vocab: Int,
):
    """Step D (NSP0 only): categorical draw over the kept set `{p_i >= tau*}`.

    Fast path: walk the pre-gathered kept entries (`<= K` total, from
    `_step_c_gather`) accumulating `cdf += prob/total_sum`; emit the first idx
    with inclusive `cdf > u`, falling back to the last gathered idx. A
    categorical draw is order-independent, so the unsorted per-lane gather order
    is correct. Fallback path (any lane overflowed its cap — only for very large
    top_k): the original full-vocab serial walk over `{p_i >= tau*}`.
    """
    if core != 0 or thread != 0:
        return

    var sbase = _scalar_base(num_cores)
    var row_max = scratch.unsafe_offset(sbase + _SCALAR_ROW_MAX)[]
    var total_sum = scratch.unsafe_offset(sbase + _SCALAR_TOTAL_SUM)[]
    var tau_star = scratch.unsafe_offset(sbase + _SCALAR_TAU_STAR)[]
    var kept_mass = scratch.unsafe_offset(sbase + _SCALAR_KEPT_MASS)[]

    # Degenerate row (all -inf / zero mass): emit 0 (matches the argmax-fallback
    # contract). total_sum==0 means every lane was skipped.
    if total_sum <= Float32(0) or kept_mass <= Float32(0):
        out_idxs.unsafe_offset(b)[] = Int64(0)
        return

    # u in [0, kept_mass/total_sum) — draw scaled to the kept probability mass.
    var u = philox_uniform(seed, UInt64(b)) * (kept_mass / total_sum)

    # If any lane's kept count overflowed the gather cap its gathered entries are
    # incomplete -> take the full-vocab fallback (rare: only very large top_k).
    var overflow = False
    for l in range(_lanes(num_cores)):
        if (
            Int(scratch.unsafe_offset(_cnt_base(num_cores) + l)[])
            > _STEP_D_GATHER_CAP
        ):
            overflow = True
            break

    var cdf = Float32(0)
    var last_valid = -1
    var chosen = -1

    if not overflow:
        # Fast path: categorical CDF over the gathered kept entries only.
        for l in range(_lanes(num_cores)):
            var cnt_l = Int(scratch.unsafe_offset(_cnt_base(num_cores) + l)[])
            var base = l * _STEP_D_GATHER_CAP
            for e in range(cnt_l):
                last_valid = Int(gather_idx.unsafe_offset(base + e)[])
                cdf += gather_prob.unsafe_offset(base + e)[] / total_sum
                if cdf > u:
                    chosen = last_valid
                    break
            if chosen >= 0:
                break
    else:
        # Fallback: original full-vocab serial walk over {p_i >= tau*}.
        var row = logits.unsafe_offset(b * vocab)
        for i in range(vocab):
            var p = _shifted_prob[width=1](
                row.unsafe_offset(i)[], inv_t, row_max
            )
            if p >= tau_star:
                last_valid = i
                cdf += p / total_sum
                if cdf > u:
                    chosen = i
                    break

    if chosen < 0:
        chosen = last_valid if last_valid >= 0 else 0
    out_idxs.unsafe_offset(b)[] = Int64(chosen)


@inline(.always)
def _row_threshold[
    dtype: DType, //, num_cores: Int, num_pivots: Int
](
    row: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch: Pointer[Float32, MutUnsafeAnyOrigin],
    inv_t: Float32,
    k: Int,
    top_p: Float32,
    core: Int,
    thread: UInt32,
    row_start: Int,
    row_end: Int,
    bisect_iters: Int,
) -> Tuple[Float32, Float32, Float32]:
    """Runs steps A to C on one row, on every thread of every core.

    Leaves the row max, the total mass and the largest probability in the
    scalar slots of `scratch`.

    Returns:
        `(row_max, max_prob, tau)`, where `tau` is the smallest threshold the
        search accepted, or `max_prob` when it accepted none.
    """
    var sbase = _scalar_base(num_cores)

    # --- Step A: row max of logit*inv_t ---
    _step_a_row_max[num_cores](
        row, scratch, inv_t, core, thread, row_start, row_end
    )
    global_barrier[num_cores]()

    if core == 0 and thread == 0:
        var rmax = _NEG_INF_F32
        for s in range(_lanes(num_cores)):
            var v = scratch.unsafe_offset(s)[]
            if v > rmax:
                rmax = v
        scratch.unsafe_offset(sbase + _SCALAR_ROW_MAX)[] = rmax
    global_barrier[num_cores]()

    var row_max = scratch.unsafe_offset(sbase + _SCALAR_ROW_MAX)[]

    # --- Step B: exp-sum + max_prob ---
    _step_b_exp_sum[num_cores](
        row, scratch, inv_t, row_max, core, thread, row_start, row_end
    )
    global_barrier[num_cores]()

    if core == 0 and thread == 0:
        var tsum = Float32(0)
        var mprob = Float32(0)
        for s in range(_lanes(num_cores)):
            tsum += scratch.unsafe_offset(_lanes(num_cores) + s)[]
            # max-p partials live in the A region (slots [0..L-1]).
            var mp_s = scratch.unsafe_offset(s)[]
            if mp_s > mprob:
                mprob = mp_s
        scratch.unsafe_offset(sbase + _SCALAR_TOTAL_SUM)[] = tsum
        # Bisect over un-normalized p (= exp_approx(z)). The true achievable
        # max is the folded per-lane max (~1.0 but not exactly), so tau* can
        # never exceed it -> the argmax lane is always keepable at T->0.
        scratch.unsafe_offset(sbase + _SCALAR_MAX_PROB)[] = mprob
    global_barrier[num_cores]()

    var total_sum = scratch.unsafe_offset(sbase + _SCALAR_TOTAL_SUM)[]
    var max_prob = scratch.unsafe_offset(sbase + _SCALAR_MAX_PROB)[]

    # --- Step C: k-ary bisection over [0, max_prob] for tau* ---
    # accept(tau) := {p_i >= tau} fits both caps (cnt <= k AND mass <=
    # p*total_sum). Higher tau -> smaller set, so accept is MONOTONE
    # increasing in tau (once true, stays true). Each pass tests M ordered
    # pivots tau_0 < .. < tau_{M-1} in ONE vocab pass; `hi` moves to the
    # smallest accepted pivot (still >= tau*) and `lo` to the largest
    # rejected one, so `[lo,hi]` shrinks by (M+1)x per pass and `hi` stays the
    # smallest-known accepted threshold -- it never drops below the true tau*
    # (subset guarantee). When NO pivot is accepted `hi` is left untouched,
    # so at T->0 (no lane keepable below max_prob) `hi` stays at `max_prob`
    # and the kept set is exactly the argmax lane (greedy-equivalence). M=1
    # recovers the plain single-pivot midpoint bisection.
    var lo = Float32(0)
    var hi = max_prob
    var mass_budget = top_p * total_sum

    for _it in range(bisect_iters):
        _step_c_count_mass_kary[num_cores, num_pivots](
            row,
            scratch,
            inv_t,
            row_max,
            lo,
            hi,
            core,
            thread,
            row_start,
            row_end,
        )
        global_barrier[num_cores]()

        if core == 0 and thread == 0:
            # Fold the M pivots and find j* = smallest accepted index (accept
            # is monotone increasing in j). Then: new hi = tau_{j*} (smallest
            # accepted), new lo = tau_{j*-1} (largest rejected, or old lo when
            # j*=0). No pivot accepted -> raise lo to tau_{M-1}, keep hi.
            # new_lo/new_hi are verified rejected/accepted by construction, so
            # the invariant holds even if the fold were not perfectly
            # monotone.
            var span = hi - lo
            var cnt_base = _cnt_base(num_cores)
            var mass_base = _mass_base(num_cores)
            var stride = _lanes(num_cores)
            var accepted_j = -1
            comptime for j in range(num_pivots):
                if accepted_j < 0:
                    var cnt = Float32(0)
                    var mass = Float32(0)
                    for s in range(stride):
                        cnt += scratch.unsafe_offset(
                            cnt_base + j * stride + s
                        )[]
                        mass += scratch.unsafe_offset(
                            mass_base + j * stride + s
                        )[]
                    if (cnt <= Float32(k)) and (mass <= mass_budget):
                        accepted_j = j
            # Reconstruct bounds with the SAME `_kary_pivot` the count pass
            # tested, so `new_hi` is bit-identical to the accepted pivot (no
            # <=1 ULP drift that could admit an extra token past cnt<=k).
            var new_lo = lo
            var new_hi = hi
            if accepted_j < 0:
                new_lo = _kary_pivot(lo, span, num_pivots, num_pivots)
            else:
                new_hi = _kary_pivot(lo, span, accepted_j + 1, num_pivots)
                if accepted_j > 0:
                    new_lo = _kary_pivot(lo, span, accepted_j, num_pivots)
            scratch.unsafe_offset(sbase + _SCALAR_LO)[] = new_lo
            scratch.unsafe_offset(sbase + _SCALAR_HI)[] = new_hi
        global_barrier[num_cores]()

        lo = scratch.unsafe_offset(sbase + _SCALAR_LO)[]
        hi = scratch.unsafe_offset(sbase + _SCALAR_HI)[]

    return (row_max, max_prob, hi)


@inline(.never)
def fused_token_sampling_kernel[
    dtype: DType, //, num_cores: Int, num_pivots: Int = _DEFAULT_NUM_PIVOTS
](
    out_idxs: Pointer[Int64, MutUnsafeAnyOrigin],
    logits: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    scratch: Pointer[Float32, MutUnsafeAnyOrigin],
    gather_idx: Pointer[Int64, MutUnsafeAnyOrigin],
    gather_prob: Pointer[Float32, MutUnsafeAnyOrigin],
    K: Pointer[Int64, MutUnsafeAnyOrigin],
    temperature: Pointer[Float32, MutUnsafeAnyOrigin],
    top_p: Pointer[Float32, MutUnsafeAnyOrigin],
    min_p: Pointer[Float32, MutUnsafeAnyOrigin],
    seed: Pointer[UInt64, MutUnsafeAnyOrigin],
    batch: Int,
    vocab: Int,
    bisect_iters: Int,
):
    """General sampler: temperature softmax -> k-ary bisection -> min_p -> draw.

    Steps A-D run as separate `@inline(.never)` calls with `global_barrier[num_cores]()`
    between (inlining the chain hangs the JIT). One row at a time (M1). Step C is
    a `num_pivots`-ary bisection: each of `bisect_iters` passes tests M pivots in
    one vocab pass and narrows `[lo,hi]` by `(M+1)x` for the same 2 barriers. The
    `gather_idx`/`gather_prob` DDR buffers hold the Step-D kept set gathered by
    `_step_c_gather` during the final tau* pass
    (`_lanes(num_cores) * _STEP_D_GATHER_CAP` entries; per-lane segments).
    """
    comptime assert (
        1 <= num_pivots <= _MAX_PIVOTS
    ), "num_pivots must be in [1, _MAX_PIVOTS] (scratch layout is sized for it)"
    var core = Int(npu_core_idx())
    var thread = UInt32(npu_thread_idx())
    var sbase = _scalar_base(num_cores)

    # Columns owned by this core: a contiguous [row_start, row_end) slice.
    var cols_per_core = ceildiv(vocab, num_cores)
    var row_start = core * cols_per_core
    if row_start > vocab:
        row_start = vocab
    var row_end = row_start + cols_per_core
    if row_end > vocab:
        row_end = vocab

    for b in range(batch):
        var inv_t = Float32(1) / max(
            temperature.unsafe_offset(b)[], Float32(1e-6)
        )
        var k = Int(K.unsafe_offset(b)[])
        var p = top_p.unsafe_offset(b)[]
        var mp = min_p.unsafe_offset(b)[]
        var row = logits.unsafe_offset(b * vocab)

        var row_max, max_prob, tau_star = _row_threshold[
            num_cores=num_cores, num_pivots=num_pivots
        ](
            row,
            scratch,
            inv_t,
            k,
            p,
            core,
            thread,
            row_start,
            row_end,
            bisect_iters,
        )

        # --- Step C': min_p ---
        if mp != Float32(0):
            var mp_tau = mp * max_prob
            if mp_tau > tau_star:
                tau_star = mp_tau

        # Recompute kept_mass at the final tau* (one more count/mass pass) AND
        # gather the kept (idx, prob) pairs into per-lane segments for Step D.
        _step_c_gather[num_cores](
            row,
            scratch,
            gather_idx,
            gather_prob,
            inv_t,
            row_max,
            tau_star,
            core,
            thread,
            row_start,
            row_end,
        )
        global_barrier[num_cores]()

        if core == 0 and thread == 0:
            var mass = Float32(0)
            var mass_base = _mass_base(num_cores)
            for s in range(_lanes(num_cores)):
                mass += scratch.unsafe_offset(mass_base + s)[]
            scratch.unsafe_offset(sbase + _SCALAR_TAU_STAR)[] = tau_star
            scratch.unsafe_offset(sbase + _SCALAR_KEPT_MASS)[] = mass
        global_barrier[num_cores]()

        # --- Step D: draw on NSP0 ---
        _step_d_draw[num_cores](
            logits,
            out_idxs,
            scratch,
            gather_idx,
            gather_prob,
            inv_t,
            seed.unsafe_offset(b)[],
            b,
            core,
            thread,
            vocab,
        )
        global_barrier[num_cores]()


def fused_token_sampling_full[
    dtype: DType, //, num_cores: Int
](
    out_idxs: Pointer[Int64, MutUnsafeAnyOrigin],
    logits: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    K: Pointer[Int64, MutUnsafeAnyOrigin],
    temperature: Pointer[Float32, MutUnsafeAnyOrigin],
    top_p: Pointer[Float32, MutUnsafeAnyOrigin],
    min_p: Pointer[Float32, MutUnsafeAnyOrigin],
    seed: Pointer[UInt64, MutUnsafeAnyOrigin],
    batch: Int,
    vocab: Int,
    ctx: DeviceContext,
) raises:
    """Host wrapper: allocate DDR scratch + dispatch the general sampler."""
    comptime bisect_iters = _DEFAULT_BISECT_ITERS
    # A + B + (_MAX_PIVOTS count-blocks) + (_MAX_PIVOTS mass-blocks) + scalars.
    var scratch = ctx.enqueue_create_buffer[.float32](
        _scalar_base(num_cores) + _NUM_SCALARS
    )
    # Step-D gather buffers: per-lane (idx, prob) segments, `CAP` slots per lane.
    var gather_idx = ctx.enqueue_create_buffer[.int64](
        _lanes(num_cores) * _STEP_D_GATHER_CAP
    )
    var gather_prob = ctx.enqueue_create_buffer[.float32](
        _lanes(num_cores) * _STEP_D_GATHER_CAP
    )

    comptime func = fused_token_sampling_kernel[dtype=dtype, num_cores]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        out_idxs,
        logits,
        scratch.unsafe_ptr().as_unsafe_any_origin(),
        gather_idx.unsafe_ptr().as_unsafe_any_origin(),
        gather_prob.unsafe_ptr().as_unsafe_any_origin(),
        K,
        temperature,
        top_p,
        min_p,
        seed,
        batch,
        vocab,
        bisect_iters,
    )

    _ = scratch
    _ = gather_idx
    _ = gather_prob


# ===-----------------------------------------------------------------------===#
# MAX op registration — mirrors kernels.mojo:1831-1908
# ===-----------------------------------------------------------------------===#


@extensibility.register("sampler.fused_token_sampling", DRAGONFLY)
struct Struct_fused_token_sampling:
    @inline(.always)
    @staticmethod
    def execute[
        _trace_name: StaticString,
    ](
        out_idxs: Some[Output & Tensor],
        K: Some[Input & Tensor],
        max_k: Scalar,
        temperature: Some[Input & Tensor],
        top_p: Some[Input & Tensor],
        min_top_p: Float32,
        min_p: Some[Input & Tensor],
        seed: Some[Input & Tensor],
        input: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(out_idxs), TileTensorable)
        comptime assert conforms_to(type_of(K), TileTensorable)
        comptime assert conforms_to(type_of(temperature), TileTensorable)
        comptime assert conforms_to(type_of(top_p), TileTensorable)
        comptime assert conforms_to(type_of(min_p), TileTensorable)
        comptime assert conforms_to(type_of(seed), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime rank = type_of(out_idxs).rank
        comptime out_idx_type = type_of(out_idxs).dtype
        comptime assert type_of(K).rank == 1
        comptime assert type_of(temperature).rank == 1
        comptime assert type_of(top_p).rank == 1
        comptime assert type_of(min_p).rank == 1
        comptime assert type_of(seed).rank == 1
        comptime assert type_of(input).rank == rank
        comptime assert (
            out_idx_type == .int64
        ), "sampler.fused_token_sampling: out_idxs must be int64"

        # The QAIC sampler overlay is attached only to on-device sampler graphs
        # (the pipeline drops it when --sample-on-host routes sampling to the
        # host CPU), so this override only ever runs on the NPU (gpu) target.
        comptime if not ctx.target.is_accelerator():
            raise Error(
                (
                    "sampler.fused_token_sampling: QAIC overlay supports only"
                    " the gpu (NPU) target, got "
                ),
                ctx.target.device_kind_label(),
            )

        # logits: [batch, vocab] row-major (rank 2). out_idxs: [batch, 1].
        comptime assert (
            rank == 2
        ), "sampler.fused_token_sampling on QAIC: rank-2 logits only"

        var batch = Int(Int(input.shape()[0].value()))
        var vocab = Int(Int(input.shape()[1].value()))

        var out_ptr = (
            out_idxs.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_bitcast[Int64]()
            .as_unsafe_any_origin()
        )

        # max_k == 1: greedy argmax fast path (mirrors kernels.mojo:1859).
        # K/top_p/temperature/min_p/seed are irrelevant when only the top token
        # is ever drawn.
        _ = min_top_p
        if Int(max_k) == 1:
            _ = K
            _ = temperature
            _ = top_p
            _ = min_p
            _ = seed
            fused_token_sampling_argmax[num_cores=DRAGONFLY_NUM_CORES](
                out_ptr,
                input.to_tile_tensor()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                batch,
                vocab,
                ctx,
            )
            return

        # General path: temperature softmax -> bisection -> min_p -> draw.
        fused_token_sampling_full[num_cores=DRAGONFLY_NUM_CORES](
            out_ptr,
            input.to_tile_tensor()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            K.to_tile_tensor[DType.int64]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            temperature.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            top_p.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            min_p.to_tile_tensor[DType.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            seed.to_tile_tensor[DType.uint64]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            batch,
            vocab,
            ctx,
        )
