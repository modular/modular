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
"""Gated DeltaNet recurrence for the Dragonfly NPU backend.

The NPU implementation of the `gated_delta_recurrence_fwd` custom op, the
second half of the Gated DeltaNet layer of Qwen3.5 and Qwen3.8-Flash-Next
after `gated_delta_conv1d_fwd`. The GPU reference is
`max/kernels/src/state_space/gated_delta.mojo`; per sequence, value head `h`
and token `t`, with `S` the head's `[KD, VD]` state:

```text
S        = decay[t, h] * S
kv       = (k[t]^T S) / |k[t]|
S        = S + (k[t] / |k[t]|) (beta[t, h] * (v[t] - kv))^T
out[t]   = (q[t]^T S) / (|q[t]| sqrt(KD))
```

`q` and `k` are the key head `h // (nv // nk)` of the conv output, and the
norms carry a `1e-6` inside the square root. The layer applies the norm and
the output gate afterwards.

Operands (see `max/python/max/nn/_graph_ops/state_space/gated_delta.py`):

    recurrence_output : [total_seq_len, value_dim]          (OUT)
    qkv_conv_output   : [total_seq_len, conv_dim]           Q | K | V
    decay_per_token   : [total_seq_len, num_value_heads]
    beta_per_token    : [total_seq_len, num_value_heads]
    recurrent_state   : [max_slots, nv, KD, VD]             (MUTATED)
    slot_idx          : [batch_size]                        uint32
    input_row_offsets : [batch_size + 1]                    uint32

`gated_delta_recurrence_fwd_npu` is one launch over every core. A unit of
work is one (sequence, value head): the units are split across the cores
by token count, and each core walks its units in tiles of up to
`_TILE_TOKENS` tokens. The DMA thread stages each tile's Q, K and V slices
and its decay and beta columns in VTCM, and each unit's state as an fp32
`[KD, VD]` tile, one tile ahead of the compute threads. The compute threads
first split the tile's tokens to reduce the norms and broadcast every Q and
K element and per-token scalar to its own fp32 vector; then the first
`VD / fp32 lanes` of them each own one fp32 vector of the state's columns
and walk the tokens in order, leaving any remaining compute threads idle
for that pass. The state pass thus reads only vectors: a scalar load from
VTCM stalls the thread, and `SIMD`'s splat and reductions move lanes one at
a time.

`k^T S` and `q^T S` against the decayed, updated state expand into the
previous state's products, so each token is one pass over the state: it
applies token `t`'s update and accumulates token `t + 1`'s products:

```text
kv     = decay * (k^T S_prev) / |k|
out    = (decay * (q^T S_prev) + (k . q) * factor) * query_factor
factor = beta * (v - kv) / |k|
```

The state is fp32 in VTCM whatever the pool stores; fp16 and bf16 convert in
integer arithmetic, as in `conv1d.mojo`.

No two sequences of a batch may share a pool slot.
"""

from std.math import ceildiv, rsqrt
from std.memory import bitcast
from std.sys import size_of

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import sync_threads
from qaic_max.target import npu_core_idx, npu_thread_idx
from qaic_max.vtcm import VTCMAllocator

from ..utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps
from .hvx import (
    COMPUTE_THREADS,
    DMA_THREAD,
    F32_LANES,
    dma_copy,
    from_f32,
    splat_f32,
    to_f32,
)


comptime RECURRENCE_EPS: Float32 = 1e-6

comptime _TILE_TOKENS: Int = 64
"""Tokens of one unit staged per step. Each holds `2 * KD` broadcast
vectors, 32 KiB at `KD = 128`."""

comptime _UNIT_OVERHEAD: Int = 16
"""The cost of a unit's state round trip, in tokens, when splitting units
across the cores."""

comptime _SCALARS: Int = 5
"""Per-token scalars the prep phase leaves, each broadcast to a vector: the
query factor, the decay, the decay and the beta over the key norm, and
`k . q`."""

comptime _MAX_HANDLES: Int = 8


@always_inline
def _seq_len(roff: Pointer[UInt32, MutUnsafeAnyOrigin], b: Int) -> Int:
    return Int(roff.unsafe_offset(b + 1)[]) - Int(roff.unsafe_offset(b)[])


@always_inline
def _core_units(
    core_id: Int,
    num_cores: Int,
    roff: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    nv: Int,
) -> Tuple[Int, Int]:
    """Returns the `[lo, hi)` range of `b * nv + h` units the core owns.

    A unit belongs to the core its cost midpoint falls on, a unit costing
    its token count plus `_UNIT_OVERHEAD`; empty sequences cost nothing and
    are skipped by the walk.
    """
    var total = 0
    for b in range(batch_size):
        var n = _seq_len(roff, b)
        if n > 0:
            total += (n + _UNIT_OVERHEAD) * nv
    var lo = 0
    var hi = 0
    var found = False
    var prefix = 0
    for b in range(batch_size):
        var n = _seq_len(roff, b)
        if n == 0:
            continue
        var cost = n + _UNIT_OVERHEAD
        for h in range(nv):
            if (2 * prefix + cost) * num_cores // (2 * total) == core_id:
                if not found:
                    lo = b * nv + h
                    found = True
                hi = b * nv + h + 1
            prefix += cost
    return (lo, hi)


@always_inline
def _next_step(
    u: Int,
    t0: Int,
    u_hi: Int,
    nv: Int,
    roff: Pointer[UInt32, MutUnsafeAnyOrigin],
) -> Tuple[Int, Int]:
    """Returns the step after tile `t0` of unit `u`; `u_hi` when done."""
    if t0 + _TILE_TOKENS < _seq_len(roff, u // nv):
        return (u, t0 + _TILE_TOKENS)
    var v = u + 1
    while v < u_hi and _seq_len(roff, v // nv) == 0:
        v += 1
    return (v, 0)


@always_inline
def _submit(
    handle: UInt32,
    mut handles: Array[UInt32, _MAX_HANDLES],
    mut count: Int,
):
    handles[count] = handle
    count += 1


@always_inline
def _wait_all(handles: Array[UInt32, _MAX_HANDLES], count: Int):
    for i in range(count):
        _ = DMAOps.wait(handles[i])


@always_inline
def _as_bytes[
    dtype: DType
](p: Pointer[Scalar[dtype], MutUnsafeAnyOrigin]) -> Pointer[
    UInt8, MutUnsafeAnyOrigin
]:
    return p.unsafe_bitcast[UInt8]()


def _rotate_mask[n: Int]() -> Array[SIMDLength, F32_LANES]:
    var mask = Array[SIMDLength, F32_LANES](fill=0)
    for i in range(F32_LANES):
        mask[i] = (i + n) % F32_LANES
    return mask^


@always_inline
def _hsum[
    width: Int
](v: SIMD[DType.float32, width]) -> SIMD[DType.float32, F32_LANES]:
    """Sums the lanes into every lane of one fp32 vector, by a rotate-and-add
    tree."""
    comptime assert width % F32_LANES == 0
    var acc = v.slice[F32_LANES]()
    comptime for i in range(1, width // F32_LANES):
        acc += v.slice[F32_LANES, offset=i * F32_LANES]()
    comptime for step in range(5):
        acc += acc.shuffle[_rotate_mask[(F32_LANES // 2) >> step]()]()
    return acc


def _lane_mask[j: Int]() -> Array[SIMDLength, F32_LANES]:
    var mask = Array[SIMDLength, F32_LANES](fill=0)
    for i in range(F32_LANES):
        mask[i] = j
    return mask^


@always_inline
def _rsqrt(x: SIMD[DType.float32, F32_LANES]) -> SIMD[DType.float32, F32_LANES]:
    """Returns `1 / sqrt(x)` for positive `x`, to fp32 accuracy.

    The bit-pattern estimate is within 3.5% and each Newton step squares the
    error, so three reach fp32 rounding; the generic `rsqrt` runs per lane.
    """
    comptime U = SIMD[DType.int32, F32_LANES]
    var y = bitcast[DType.float32, F32_LANES](
        U(0x5F3759DF) - (bitcast[DType.int32, F32_LANES](x) >> 1)
    )
    var half_x = x * splat_f32(0.5)
    comptime for _ in range(3):
        y = y * (splat_f32(1.5) - half_x * y * y)
    return y


@__llvm_metadata(`llvm.hexagon_hvx`)
def _recurrence_prep[
    work_dtype: DType, //, KD: Int
](
    q_in: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    k_in: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    decay_in: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    beta_in: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    q_splat: Pointer[Float32, MutUnsafeAnyOrigin],
    k_splat: Pointer[Float32, MutUnsafeAnyOrigin],
    scalars: Pointer[Float32, MutUnsafeAnyOrigin],
    t_lo: Int,
    t_hi: Int,
):
    """Leaves tokens `[t_lo, t_hi)` of a tile as the state pass reads them:
    each Q and K element and each per-token scalar broadcast to an fp32
    vector."""
    comptime L = F32_LANES
    comptime V = SIMD[DType.float32, L]
    comptime assert KD % L == 0, "key_head_dim must be whole fp32 vectors"
    var query_scale = splat_f32(rsqrt(Float32(KD)))
    var eps = splat_f32(RECURRENCE_EPS)
    for t in range(t_lo, t_hi):
        var qq = V(0)
        var kk = V(0)
        var qk = V(0)
        comptime for c in range(0, KD, L):
            var q = to_f32(q_in.unsafe_load[width=L](t * KD + c))
            var k = to_f32(k_in.unsafe_load[width=L](t * KD + c))
            qq += q * q
            kk += k * k
            qk += q * k
            var qw = bitcast[DType.int32, L](q)
            var kw = bitcast[DType.int32, L](k)
            comptime for j in range(L):
                q_splat.unsafe_store[width=L](
                    (t * KD + c + j) * L,
                    bitcast[DType.float32, L](qw.shuffle[_lane_mask[j]()]()),
                )
                k_splat.unsafe_store[width=L](
                    (t * KD + c + j) * L,
                    bitcast[DType.float32, L](kw.shuffle[_lane_mask[j]()]()),
                )
        var k_inv = _rsqrt(_hsum(kk) + eps)
        var decay = splat_f32(decay_in.unsafe_offset(t)[].cast[DType.float32]())
        var at = t * _SCALARS * L
        scalars.unsafe_store[width=L](at, _rsqrt(_hsum(qq) + eps) * query_scale)
        scalars.unsafe_store[width=L](at + L, decay)
        scalars.unsafe_store[width=L](at + 2 * L, decay * k_inv)
        scalars.unsafe_store[width=L](
            at + 3 * L,
            splat_f32(beta_in.unsafe_offset(t)[].cast[DType.float32]()) * k_inv,
        )
        scalars.unsafe_store[width=L](at + 4 * L, _hsum(qk))


@__llvm_metadata(`llvm.hexagon_hvx`)
def _recurrence_tile[
    work_dtype: DType, //, KD: Int, VD: Int
](
    state: Pointer[Float32, MutUnsafeAnyOrigin],
    q_splat: Pointer[Float32, MutUnsafeAnyOrigin],
    k_splat: Pointer[Float32, MutUnsafeAnyOrigin],
    scalars: Pointer[Float32, MutUnsafeAnyOrigin],
    v_in: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    out_rows: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    n_tok: Int,
    c0: Int,
):
    """Runs a tile's `n_tok` tokens over columns `[c0, c0 + F32_LANES)` of
    the fp32 `[KD, VD]` state."""
    comptime L = F32_LANES
    comptime V = SIMD[DType.float32, L]
    var sk = V(0)
    var sq = V(0)
    for k in range(KD):
        var s = state.unsafe_load[width=L](k * VD + c0)
        sk += s * k_splat.unsafe_load[width=L](k * L)
        sq += s * q_splat.unsafe_load[width=L](k * L)
    for t in range(n_tok):
        var at = t * _SCALARS * L
        var decay = scalars.unsafe_load[width=L](at + L)
        var v = to_f32(v_in.unsafe_load[width=L](t * VD + c0))
        var factor = (
            v - sk * scalars.unsafe_load[width=L](at + 2 * L)
        ) * scalars.unsafe_load[width=L](at + 3 * L)
        out_rows.unsafe_store[width=L](
            t * VD + c0,
            from_f32[work_dtype](
                (sq * decay + factor * scalars.unsafe_load[width=L](at + 4 * L))
                * scalars.unsafe_load[width=L](at)
            ),
        )
        # The last token of the tile has no next token; its products are
        # taken against its own rows and discarded.
        var nxt = t + 1 if t + 1 < n_tok else t
        var k_t = k_splat.unsafe_offset(t * KD * L)
        var k_next = k_splat.unsafe_offset(nxt * KD * L)
        var q_next = q_splat.unsafe_offset(nxt * KD * L)
        var sk_part = Array[V, 4](fill=V(0))
        var sq_part = Array[V, 4](fill=V(0))
        for k0 in range(0, KD, 4):
            comptime for j in range(4):
                var k = k0 + j
                var s = state.unsafe_load[width=L](
                    k * VD + c0
                ) * decay + factor * k_t.unsafe_load[width=L](k * L)
                state.unsafe_store[width=L](k * VD + c0, s)
                sk_part[j] += s * k_next.unsafe_load[width=L](k * L)
                sq_part[j] += s * q_next.unsafe_load[width=L](k * L)
        sk = (sk_part[0] + sk_part[1]) + (sk_part[2] + sk_part[3])
        sq = (sq_part[0] + sq_part[1]) + (sq_part[2] + sq_part[3])


@__llvm_metadata(`llvm.hexagon_hvx`)
def _recurrence_prep_flat[
    work_dtype: DType, //, KD: Int
](
    q_in: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    k_in: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    decay_in: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    beta_in: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    scalars: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """`_recurrence_prep` for one token without the per-element broadcasts:
    leaves the five per-token scalars of `_recurrence_tile` (query factor,
    decay, decay / |k|, beta / |k|, q . k) each across an fp32 vector."""
    comptime L = F32_LANES
    comptime V = SIMD[DType.float32, L]
    comptime assert KD % L == 0, "key_head_dim must be whole fp32 vectors"
    var query_scale = splat_f32(rsqrt(Float32(KD)))
    var eps = splat_f32(RECURRENCE_EPS)
    var qq = V(0)
    var kk = V(0)
    var qk = V(0)
    comptime for c in range(0, KD, L):
        var q = to_f32(q_in.unsafe_load[width=L](c))
        var k = to_f32(k_in.unsafe_load[width=L](c))
        qq += q * q
        kk += k * k
        qk += q * k
    var k_inv = _rsqrt(_hsum(kk) + eps)
    var decay = splat_f32(decay_in[].cast[DType.float32]())
    scalars.unsafe_store[width=L](0, _rsqrt(_hsum(qq) + eps) * query_scale)
    scalars.unsafe_store[width=L](L, decay)
    scalars.unsafe_store[width=L](2 * L, decay * k_inv)
    scalars.unsafe_store[width=L](
        3 * L, splat_f32(beta_in[].cast[DType.float32]()) * k_inv
    )
    scalars.unsafe_store[width=L](4 * L, _hsum(qk))


@__llvm_metadata(`llvm.hexagon_hvx`)
def _recurrence_rows_dots[
    KD: Int, VD: Int
](
    state: Pointer[Float32, MutUnsafeAnyOrigin],
    q: Pointer[Float32, MutUnsafeAnyOrigin],
    k: Pointer[Float32, MutUnsafeAnyOrigin],
    r0: Int,
    r1: Int,
    dst: Pointer[Float32, MutUnsafeAnyOrigin],
):
    """First pass of the one-token recurrence over state rows `[r0, r1)` of an
    fp32 `[KD, VD]` tile: the partial `k^T S` into `dst[0, VD)` and `q^T S`
    into `dst[VD, 2 VD)`, per column, against the undecayed state."""
    comptime L = F32_LANES
    comptime V = SIMD[DType.float32, L]
    comptime NV = VD // L
    comptime assert VD % L == 0, "the tile's columns are whole fp32 vectors"
    var sk_a = Array[V, NV](fill=V(0))
    var sk_b = Array[V, NV](fill=V(0))
    var sq_a = Array[V, NV](fill=V(0))
    var sq_b = Array[V, NV](fill=V(0))
    for r in range(r0, r1, 2):
        var k0 = splat_f32(k.unsafe_load(r))
        var q0 = splat_f32(q.unsafe_load(r))
        var k1 = splat_f32(k.unsafe_load(r + 1))
        var q1 = splat_f32(q.unsafe_load(r + 1))
        comptime for j in range(NV):
            var s0 = state.unsafe_load[width=L](r * VD + j * L)
            var s1 = state.unsafe_load[width=L]((r + 1) * VD + j * L)
            sk_a[j] += s0 * k0
            sq_a[j] += s0 * q0
            sk_b[j] += s1 * k1
            sq_b[j] += s1 * q1
    comptime for j in range(NV):
        dst.unsafe_store[width=L](j * L, sk_a[j] + sk_b[j])
        dst.unsafe_store[width=L](VD + j * L, sq_a[j] + sq_b[j])


@__llvm_metadata(`llvm.hexagon_hvx`)
def _recurrence_finish[
    VD: Int, NT: Int
](
    part: Pointer[Float32, MutUnsafeAnyOrigin],
    scalars: Pointer[Float32, MutUnsafeAnyOrigin],
    v_in: Pointer[Float32, MutUnsafeAnyOrigin],
    factor: Pointer[Float32, MutUnsafeAnyOrigin],
    rec: Pointer[Float32, MutUnsafeAnyOrigin],
    write_rec: Bool,
):
    """Sums the `NT` threads' partials of `_recurrence_rows_dots` (`part`, `NT`
    blocks of `2 * VD`, in thread order) and finishes the token: the update
    factor `(v - decay/|k| k^T S) beta/|k|` into `factor [VD]`."""
    comptime L = F32_LANES
    comptime V = SIMD[DType.float32, L]
    comptime NV = VD // L
    var query = scalars.unsafe_load[width=L](0)
    var decay = scalars.unsafe_load[width=L](L)
    var decay_kinv = scalars.unsafe_load[width=L](2 * L)
    var beta_kinv = scalars.unsafe_load[width=L](3 * L)
    var qk = scalars.unsafe_load[width=L](4 * L)
    comptime for j in range(NV):
        var sk = V(0)
        var sq = V(0)
        comptime for t in range(NT):
            sk += part.unsafe_load[width=L](t * 2 * VD + j * L)
            sq += part.unsafe_load[width=L](t * 2 * VD + VD + j * L)
        var v = v_in.unsafe_load[width=L](j * L)
        var f = (v - sk * decay_kinv) * beta_kinv
        factor.unsafe_store[width=L](j * L, f)
        if write_rec:
            rec.unsafe_store[width=L](j * L, (sq * decay + f * qk) * query)


@__llvm_metadata(`llvm.hexagon_hvx`)
def _recurrence_rows_update[
    KD: Int, VD: Int
](
    state: Pointer[Float32, MutUnsafeAnyOrigin],
    k: Pointer[Float32, MutUnsafeAnyOrigin],
    scalars: Pointer[Float32, MutUnsafeAnyOrigin],
    factor: Pointer[Float32, MutUnsafeAnyOrigin],
    r0: Int,
    r1: Int,
):
    """Second pass over state rows `[r0, r1)`: `S[r] = decay S[r] + factor
    k[r]` per column, with `decay` from `scalars` and `factor` from
    `_recurrence_finish`."""
    comptime L = F32_LANES
    comptime V = SIMD[DType.float32, L]
    comptime NV = VD // L
    var decay = scalars.unsafe_load[width=L](L)
    var f = Array[V, NV](fill=V(0))
    comptime for j in range(NV):
        f[j] = factor.unsafe_load[width=L](j * L)
    for r in range(r0, r1):
        var kr = splat_f32(k.unsafe_load(r))
        comptime for j in range(NV):
            var at = r * VD + j * L
            state.unsafe_store[width=L](
                at, state.unsafe_load[width=L](at) * decay + f[j] * kr
            )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _widen_state[
    state_dtype: DType, //, KD: Int, VD: Int
](
    dst: Pointer[Float32, MutUnsafeAnyOrigin],
    src: Pointer[Scalar[state_dtype], MutUnsafeAnyOrigin],
    c0: Int,
):
    comptime L = F32_LANES
    for k in range(KD):
        dst.unsafe_store[width=L](
            k * VD + c0, to_f32(src.unsafe_load[width=L](k * VD + c0))
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _narrow_state[
    state_dtype: DType, //, KD: Int, VD: Int
](
    dst: Pointer[Scalar[state_dtype], MutUnsafeAnyOrigin],
    src: Pointer[Float32, MutUnsafeAnyOrigin],
    c0: Int,
):
    comptime L = F32_LANES
    for k in range(KD):
        dst.unsafe_store[width=L](
            k * VD + c0,
            from_f32[state_dtype](src.unsafe_load[width=L](k * VD + c0)),
        )


def _gated_delta_recurrence_kernel[
    work_dtype: DType,
    state_dtype: DType,
    //,
    KD: Int,
    VD: Int,
    num_cores: Int,
](
    recurrence_output: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    qkv_conv_output: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    decay_per_token: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    beta_per_token: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    recurrent_state: Pointer[Scalar[state_dtype], MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    num_value_heads: Int,
    num_key_heads: Int,
    key_dim: Int,
    conv_dim: Int,
):
    comptime T = _TILE_TOKENS
    comptime W_BYTES = size_of[Scalar[work_dtype]]()
    comptime S_BYTES = size_of[Scalar[state_dtype]]()
    comptime TILE = KD * VD
    # A pool not stored in fp32 is staged as is and converted by the compute
    # threads; an fp32 pool is staged straight into the working tile.
    comptime STAGED = state_dtype != DType.float32
    comptime assert (
        VD % F32_LANES == 0
    ), "the value head dim must be a whole number of fp32 vectors"
    # The state pass gives one fp32 vector of columns to each of the first
    # `STATE_THREADS` compute threads; a core with more HVX threads than the
    # state needs (VD < COMPUTE_THREADS * F32_LANES) leaves the rest idle
    # for that pass instead of walking columns past VD.
    comptime STATE_THREADS = VD // F32_LANES
    comptime assert STATE_THREADS <= COMPUTE_THREADS, (
        "the value head dim needs more fp32 vectors than this core has HVX"
        " threads"
    )

    var core_id = Int(npu_core_idx())
    var thread_id = UInt32(npu_thread_idx())
    var is_dma = thread_id == DMA_THREAD
    var is_compute = Int(thread_id) < COMPUTE_THREADS
    var is_state = Int(thread_id) < STATE_THREADS
    var nv = num_value_heads
    var value_dim = nv * VD
    var group = nv // num_key_heads

    var vtcm = VTCMAllocator()
    var roff = vtcm.alloc[UInt32](batch_size + 1)
    var slots = vtcm.alloc[UInt32](max(batch_size, 1))
    if is_dma:
        dma_copy(
            thread_id,
            _as_bytes(roff),
            row_offsets.unsafe_bitcast[UInt8](),
            (batch_size + 1) * 4,
        )
        dma_copy(
            thread_id,
            _as_bytes(slots),
            slot_idx.unsafe_bitcast[UInt8](),
            batch_size * 4,
        )
    _ = sync_threads(thread_id)

    var u_lo, u_hi = _core_units(core_id, num_cores, roff, batch_size, nv)
    if u_lo >= u_hi:
        return

    var q_in = vtcm.alloc[Scalar[work_dtype]](2 * T * KD)
    var k_in = vtcm.alloc[Scalar[work_dtype]](2 * T * KD)
    var v_in = vtcm.alloc[Scalar[work_dtype]](2 * T * VD)
    var decay_in = vtcm.alloc[Scalar[work_dtype]](2 * T)
    var beta_in = vtcm.alloc[Scalar[work_dtype]](2 * T)
    var out_tile = vtcm.alloc[Scalar[work_dtype]](2 * T * VD)
    var q_splat = vtcm.alloc[Float32](T * KD * F32_LANES)
    var k_splat = vtcm.alloc[Float32](T * KD * F32_LANES)
    var scalars = vtcm.alloc[Float32](T * _SCALARS * F32_LANES)
    var work = vtcm.alloc[Float32](2 * TILE)
    var staged = vtcm.alloc[Scalar[state_dtype]](2 * TILE if STAGED else 1)

    # A unit's state tile sits at a parity's slot of `staged` or `work`.
    var state_base = _as_bytes(staged) if STAGED else _as_bytes(work)
    var pool = _as_bytes(recurrent_state)

    @always_inline
    @__allow_legacy_any_origin_fields
    def submit_loads(
        u: Int,
        t0: Int,
        buf: Int,
        parity: Int,
        mut handles: Array[UInt32, _MAX_HANDLES],
        mut count: Int,
    ) {imm}:
        var b = u // nv
        var h = u % nv
        var row0 = Int(roff.unsafe_offset(b)[]) + t0
        var n_tok = min(T, _seq_len(roff, b) - t0)
        var row = qkv_conv_output.unsafe_offset(row0 * conv_dim)
        var src_stride = UInt32(conv_dim * W_BYTES)
        var q_cols = (h // group) * KD
        _submit(
            DMAOps.submit_2d(
                thread_id,
                _as_bytes(row.unsafe_offset(q_cols)),
                _as_bytes(q_in.unsafe_offset(buf * T * KD)),
                UInt32(n_tok),
                UInt32(KD * W_BYTES),
                UInt32(KD * W_BYTES),
                src_stride,
                0,
            ),
            handles,
            count,
        )
        _submit(
            DMAOps.submit_2d(
                thread_id,
                _as_bytes(row.unsafe_offset(key_dim + q_cols)),
                _as_bytes(k_in.unsafe_offset(buf * T * KD)),
                UInt32(n_tok),
                UInt32(KD * W_BYTES),
                UInt32(KD * W_BYTES),
                src_stride,
                0,
            ),
            handles,
            count,
        )
        _submit(
            DMAOps.submit_2d(
                thread_id,
                _as_bytes(row.unsafe_offset(2 * key_dim + h * VD)),
                _as_bytes(v_in.unsafe_offset(buf * T * VD)),
                UInt32(n_tok),
                UInt32(VD * W_BYTES),
                UInt32(VD * W_BYTES),
                src_stride,
                0,
            ),
            handles,
            count,
        )
        _submit(
            DMAOps.submit_2d(
                thread_id,
                _as_bytes(decay_per_token.unsafe_offset(row0 * nv + h)),
                _as_bytes(decay_in.unsafe_offset(buf * T)),
                UInt32(n_tok),
                UInt32(W_BYTES),
                UInt32(W_BYTES),
                UInt32(nv * W_BYTES),
                0,
            ),
            handles,
            count,
        )
        _submit(
            DMAOps.submit_2d(
                thread_id,
                _as_bytes(beta_per_token.unsafe_offset(row0 * nv + h)),
                _as_bytes(beta_in.unsafe_offset(buf * T)),
                UInt32(n_tok),
                UInt32(W_BYTES),
                UInt32(W_BYTES),
                UInt32(nv * W_BYTES),
                0,
            ),
            handles,
            count,
        )
        if t0 == 0:
            _submit(
                DMAOps.submit_linear_copy(
                    thread_id,
                    pool.unsafe_offset(
                        (Int(slots.unsafe_offset(u // nv)[]) * nv + u % nv)
                        * TILE
                        * S_BYTES
                    ),
                    TILE * S_BYTES,
                    state_base.unsafe_offset(parity * TILE * S_BYTES),
                    0,
                ),
                handles,
                count,
            )

    @always_inline
    @__allow_legacy_any_origin_fields
    def submit_stores(
        u: Int,
        t0: Int,
        buf: Int,
        parity: Int,
        mut handles: Array[UInt32, _MAX_HANDLES],
        mut count: Int,
    ) {imm}:
        var b = u // nv
        var row0 = Int(roff.unsafe_offset(b)[]) + t0
        var n_tok = min(T, _seq_len(roff, b) - t0)
        _submit(
            DMAOps.submit_2d(
                thread_id,
                _as_bytes(out_tile.unsafe_offset(buf * T * VD)),
                _as_bytes(
                    recurrence_output.unsafe_offset(
                        row0 * value_dim + (u % nv) * VD
                    )
                ),
                UInt32(n_tok),
                UInt32(VD * W_BYTES),
                UInt32(value_dim * W_BYTES),
                UInt32(VD * W_BYTES),
                0,
            ),
            handles,
            count,
        )
        if t0 + T >= _seq_len(roff, b):
            _submit(
                DMAOps.submit_linear_copy(
                    thread_id,
                    state_base.unsafe_offset(parity * TILE * S_BYTES),
                    TILE * S_BYTES,
                    pool.unsafe_offset(
                        (Int(slots.unsafe_offset(u // nv)[]) * nv + u % nv)
                        * TILE
                        * S_BYTES
                    ),
                    0,
                ),
                handles,
                count,
            )

    var c0 = Int(thread_id) * F32_LANES

    var cur_u = u_lo
    var cur_t0 = 0
    var cur_ord = 0
    var step = 0
    if is_dma:
        var handles = Array[UInt32, _MAX_HANDLES](fill=0)
        var count = 0
        submit_loads(cur_u, cur_t0, 0, 0, handles, count)
        _wait_all(handles, count)
    _ = sync_threads(thread_id)

    var prev_u = 0
    var prev_t0 = 0
    var prev_ord = 0
    var has_prev = False
    while cur_u < u_hi:
        var b = cur_u // nv
        var h = cur_u % nv
        var seq_len = _seq_len(roff, b)
        var n_tok = min(T, seq_len - cur_t0)
        var buf = step % 2
        var parity = cur_ord % 2
        var nxt_u, nxt_t0 = _next_step(cur_u, cur_t0, u_hi, nv, roff)
        var nxt_ord = cur_ord + (0 if nxt_u == cur_u else 1)

        if is_compute:
            var chunk = ceildiv(n_tok, COMPUTE_THREADS)
            var t_lo = min(Int(thread_id) * chunk, n_tok)
            _recurrence_prep[KD](
                q_in.unsafe_offset(buf * T * KD),
                k_in.unsafe_offset(buf * T * KD),
                decay_in.unsafe_offset(buf * T),
                beta_in.unsafe_offset(buf * T),
                q_splat,
                k_splat,
                scalars,
                t_lo,
                min(t_lo + chunk, n_tok),
            )
        if is_state:
            comptime if STAGED:
                if cur_t0 == 0:
                    _widen_state[KD, VD](
                        work.unsafe_offset(parity * TILE),
                        staged.unsafe_offset(parity * TILE),
                        c0,
                    )
        _ = sync_threads(thread_id)

        if is_state:
            _recurrence_tile[KD, VD](
                work.unsafe_offset(parity * TILE),
                q_splat,
                k_splat,
                scalars,
                v_in.unsafe_offset(buf * T * VD),
                out_tile.unsafe_offset(buf * T * VD),
                n_tok,
                c0,
            )
            comptime if STAGED:
                if cur_t0 + T >= seq_len:
                    _narrow_state[KD, VD](
                        staged.unsafe_offset(parity * TILE),
                        work.unsafe_offset(parity * TILE),
                        c0,
                    )
        if is_dma:
            # The previous step's write-back must land before the next unit's
            # state reuses its buffer.
            var handles = Array[UInt32, _MAX_HANDLES](fill=0)
            var count = 0
            if has_prev:
                submit_stores(
                    prev_u, prev_t0, 1 - buf, prev_ord % 2, handles, count
                )
                _wait_all(handles, count)
                count = 0
            if nxt_u < u_hi:
                submit_loads(
                    nxt_u, nxt_t0, 1 - buf, nxt_ord % 2, handles, count
                )
                _wait_all(handles, count)
        _ = sync_threads(thread_id)

        prev_u = cur_u
        prev_t0 = cur_t0
        prev_ord = cur_ord
        has_prev = True
        cur_u = nxt_u
        cur_t0 = nxt_t0
        cur_ord = nxt_ord
        step += 1

    if is_dma:
        var handles = Array[UInt32, _MAX_HANDLES](fill=0)
        var count = 0
        submit_stores(
            prev_u, prev_t0, (step - 1) % 2, prev_ord % 2, handles, count
        )
        _wait_all(handles, count)


def gated_delta_recurrence_fwd_npu[
    work_dtype: DType,
    state_dtype: DType,
    //,
    *,
    KEY_HEAD_DIM: Int,
    VALUE_HEAD_DIM: Int,
](
    recurrence_output: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    qkv_conv_output: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    decay_per_token: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    beta_per_token: Pointer[Scalar[work_dtype], MutUnsafeAnyOrigin],
    recurrent_state: Pointer[Scalar[state_dtype], MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch_size: Int,
    num_value_heads: Int,
    num_key_heads: Int,
    key_dim: Int,
    conv_dim: Int,
    ctx: DeviceContext,
) raises:
    """Runs the gated delta rule over a ragged batch, one launch across every
    core.

    All tensors are row-major and contiguous: `qkv_conv_output` steps
    `conv_dim` per token (Q in `[0, key_dim)`, K in `[key_dim, 2 * key_dim)`,
    V from `2 * key_dim`), `decay_per_token` and `beta_per_token` step
    `num_value_heads`, the output steps `num_value_heads * VALUE_HEAD_DIM`,
    and the pool steps `num_value_heads * KEY_HEAD_DIM * VALUE_HEAD_DIM` per
    slot.

    Parameters:
        work_dtype: The dtype of the conv output, decay, beta and output.
        state_dtype: The dtype of the recurrent-state pool.
        KEY_HEAD_DIM: The key head dim, a whole number of `work_dtype`
            vectors.
        VALUE_HEAD_DIM: The value head dim, a whole number of fp32 vectors
            no greater than the core's HVX thread count times the fp32
            vector width: 128.

    Args:
        recurrence_output: The `[total_seq_len, value_dim]` output.
        qkv_conv_output: The `[total_seq_len, conv_dim]` conv output.
        decay_per_token: The `[total_seq_len, num_value_heads]` decay.
        beta_per_token: The `[total_seq_len, num_value_heads]` beta gate.
        recurrent_state: The `[max_slots, nv, KD, VD]` pool.
        slot_idx: The `[batch_size]` pool slot of each sequence.
        row_offsets: The `[batch_size + 1]` ragged row offsets.
        batch_size: The number of sequences.
        num_value_heads: The value heads, a multiple of `num_key_heads`.
        num_key_heads: The key heads.
        key_dim: `num_key_heads * KEY_HEAD_DIM`.
        conv_dim: The conv output's row length.
        ctx: The device context.

    Raises:
        If the head counts do not divide, or the launch fails.
    """
    if num_key_heads <= 0 or num_value_heads % num_key_heads != 0:
        raise Error(
            "gated_delta_recurrence_fwd_npu: num_value_heads must be a"
            " multiple of num_key_heads"
        )
    comptime kernel = _gated_delta_recurrence_kernel[
        work_dtype=work_dtype,
        state_dtype=state_dtype,
        KD=KEY_HEAD_DIM,
        VD=VALUE_HEAD_DIM,
        num_cores=DRAGONFLY_NUM_CORES,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        recurrence_output,
        qkv_conv_output,
        decay_per_token,
        beta_per_token,
        recurrent_state,
        slot_idx,
        row_offsets,
        batch_size,
        num_value_heads,
        num_key_heads,
        key_dim,
        conv_dim,
    )
