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
"""`attention.glm53.kda.decode_core`: one KDA decode step in one launch.

Target: AI100 (aic100) and AI200 (aic200). Cores, compute threads, the DMA
thread and the VTCM budget come from the target (`DRAGONFLY_NUM_CORES`,
`num_hvx_threads`, `dma_thread_id`, `DRAGONFLY_VTCM_BYTES`); HMX is not used.

A decode step (one token per sequence) of the KDA layer between its
projections and `o_proj`, as `layers/kda.py` builds it from separate ops:

```text
qkv      = concat(q, k, v) in fp32                      fp16 projections in
conv     = causal_conv1d(qkv, conv_pool)                `attention.glm53.kda.conv1d`
q, k, v  = silu(conv)
out      = recurrence(q, k, v, raw_gate, beta_logits)   `attention.glm53.kda.recurrence`
normed   = (rms_norm(out) * norm_weight) * sigmoid(out_gate), to fp16
```

Every stage runs the code of the op it replaces: the conv's `_conv_rows`,
`_deal_rows` and `_interleave_window`, the recurrence's `_prepare_tokens` and
`_recurrence_columns`, and the norm as `rms_norm.mojo` orders it (multiply by
`1 / sqrt(mean(x^2) + eps)`, then by the weight). fp16 inputs widen exactly,
so the output matches the separate ops to fp32 rounding. Sigmoids use
`exp_approx_fp32` and `rcp_approx_fp32`, as the recurrence does.

Work split. The unit of independent work is a (sequence, head) pair: its conv
channels (the head's q, k and v), its gates, its state and its normed output
touch nothing of any other pair. So a core owns whole heads of whole
sequences: with at least as many cores as heads, each head gets
`cores / heads` cores and they split the batch (16 cores, 8 heads: two cores a
head, each half the sequences); with fewer cores, each core takes a run of
heads for the whole batch (4 cores: two heads each). No pool row is read by
one core and written by another, the head's RMS norm needs no cross-core sum,
and there is no cross-core barrier. At decode batch 1 on 16 cores one core of
each pair is idle, and the busy one runs the head's four value vectors on
four compute threads, as the recurrence op does on two cores.

Inside a core, per group of sequences that fits VTCM:

1. The DMA thread loads the fp16 inputs, the conv windows and, once, the
   weights; each compute thread loads the recurrent state of its own units,
   so the 64 KiB per (sequence, head) streams while the inputs land.
2. Compute threads take (head, q/k/v part, 32-channel vector) units: widen
   the input, convolve, `silu` in place, write the new conv window; the k
   part also widens the raw gate. The DMA thread then stores the conv windows
   while the threads go on.
3. Per (sequence, head): `alpha`, the q and k norms and beta.
4. The recurrence over (sequence, head, value vectors) units, each thread
   storing its own state back.
5. Per (sequence, head): the gated RMS norm into fp16, which the DMA thread
   stores.

As in the conv and recurrence ops, no two sequences of a batch name the same
pool row.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from std.math import ceildiv, sqrt
from std.utils import StaticTuple

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import hexagon_dm_wait
from qaic_max.sync import sync_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES
from qaic_max.dma import DMAOps
from .common import DMA_THREAD, NUM_COMPUTE_THREADS, split_range
from .kda_conv import (
    KERNEL_SIZE,
    _conv_rows,
    _deal_rows,
    _interleave_window,
    _sigmoid,
    _submit_bytes,
    _submit_rows,
)
from .kda_recurrence import _prepare_tokens, _recurrence_columns
from .layer_trace import (
    ST_KC_CONV,
    ST_KC_LOAD,
    ST_KC_NORM,
    ST_KC_PREP,
    ST_KC_RECUR,
    ST_KC_STORE,
    glm53_stamp,
)
from .mhc import _widen_f16

comptime _WINDOW: Int = KERNEL_SIZE - 1
comptime _PARTS: Int = 3
"""q, k and v: the conv channels of one head."""

comptime _F32_BYTES: Int = 4
comptime _F16_BYTES: Int = 2
comptime _LANES: Int = HVX_VECTOR_SIZE // _F32_BYTES
"""fp32 lanes of one HVX vector."""
comptime _HALF_LANES: Int = 64
"""fp16 lanes of one HVX vector, the width `_widen_f16` takes; `head_dim`
must be a multiple."""
comptime _TOKEN_SCALARS: Int = 3
"""Per (sequence, head): q factor, k inverse norm, beta."""

comptime _VTCM_SLACK: Int = 32 * HVX_VECTOR_SIZE
"""Alignment padding the allocations below may add, with room to spare."""

comptime _F32x = SIMD[.float32, _LANES]


@inline(.always)
def _widen_vector(
    src: Pointer[Float16, MutUnsafeAnyOrigin], offset: Int
) -> _F32x:
    """The 32 fp16 values from `offset` (a multiple of 32) in fp32, exactly.

    The conversion works on a whole vector of 64 fp16; `src + offset - offset
    % 64` must be vector aligned.
    """
    var wide = _widen_f16(
        src.unsafe_load[width=_HALF_LANES, alignment=HVX_VECTOR_SIZE](
            offset - offset % _HALF_LANES
        )
    )
    if offset % _HALF_LANES == 0:
        return wide.slice[_LANES]()
    return wide.slice[_LANES, offset=_LANES]()


@__llvm_metadata(`llvm.hexagon_hvx`)
def _conv_vector(
    x16: Pointer[Float16, MutUnsafeAnyOrigin],
    x32: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_out: Pointer[Float32, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    taps: Pointer[Float32, MutUnsafeAnyOrigin],
    hist: Pointer[Float32, MutUnsafeAnyOrigin],
    pool_in: Pointer[Float32, MutUnsafeAnyOrigin],
    pool_out: Pointer[Float32, MutUnsafeAnyOrigin],
    gate16: Pointer[Float16, MutUnsafeAnyOrigin],
    alpha: Pointer[Float32, MutUnsafeAnyOrigin],
    vector: Int,
    tokens: Int,
    head_dim: Int,
    window_stride: Int,
    deal_taps: Bool,
    widen_gate: Bool,
):
    """Runs one 32-channel vector of one (head, part) through the conv for
    every staged token.

    `x16`, `x32`, `conv_out`, `gate16` and `alpha` are `[tokens, head_dim]`;
    `taps` is `[K, head_dim]`, dealt from `weight` (`[head_dim, K]`) when
    `deal_taps`. `hist`, `pool_in` and `pool_out` are the first token's
    window blocks, the next token's `window_stride` floats on.
    """
    var col = vector * _LANES
    if deal_taps:
        _deal_rows[KERNEL_SIZE](weight, taps, head_dim, vector, vector + 1)
    for t in range(tokens):
        var row = t * head_dim + col
        x32.unsafe_store[alignment=HVX_VECTOR_SIZE](
            row, _widen_vector(x16, row)
        )
        if widen_gate:
            alpha.unsafe_store[alignment=HVX_VECTOR_SIZE](
                row, _widen_vector(gate16, row)
            )
        var token_hist = hist.unsafe_offset(t * window_stride)
        _deal_rows[_WINDOW](
            pool_in.unsafe_offset(t * window_stride),
            token_hist,
            head_dim,
            vector,
            vector + 1,
        )
        _conv_rows[KERNEL_SIZE](
            taps.unsafe_offset(col),
            token_hist.unsafe_offset(col),
            x32.unsafe_offset(col),
            conv_out.unsafe_offset(col),
            t,
            t,
            t + 1,
            head_dim,
            1,
        )
        var conv = conv_out.unsafe_load[
            width=_LANES, alignment=HVX_VECTOR_SIZE
        ](row)
        conv_out.unsafe_store[alignment=HVX_VECTOR_SIZE](
            row, conv * _sigmoid(conv)
        )
        _interleave_window[_WINDOW](
            token_hist,
            x32,
            t,
            1,
            pool_out.unsafe_offset(t * window_stride),
            head_dim,
            vector,
            vector + 1,
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _widen_blocks(
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    dst: Pointer[Float32, MutUnsafeAnyOrigin],
    first: Int,
    last: Int,
):
    """Widens 64-value blocks `[first, last)` of `src` into `dst`."""
    for block in range(first, last):
        var wide = _widen_f16(
            src.unsafe_load[width=_HALF_LANES, alignment=HVX_VECTOR_SIZE](
                block * _HALF_LANES
            )
        )
        dst.unsafe_store[alignment=HVX_VECTOR_SIZE](
            block * _HALF_LANES, wide.slice[_LANES]()
        )
        dst.unsafe_store[alignment=HVX_VECTOR_SIZE](
            block * _HALF_LANES + _LANES, wide.slice[_LANES, offset=_LANES]()
        )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _gated_rms_norm(
    values: Pointer[Float32, MutUnsafeAnyOrigin],
    gate16: Pointer[Float16, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    normed: Pointer[Float16, MutUnsafeAnyOrigin],
    head_dim: Int,
    epsilon: Float32,
):
    """One head's `((x / rms(x)) * weight) * sigmoid(gate)` into fp16.

    The order is `rms_norm.mojo`'s with `multiply_before_cast=False` in fp32,
    then the layer's sigmoid gate and the cast to the model dtype.
    """
    var sum_sq = _F32x(0)
    for c in range(0, head_dim, _LANES):
        var x = values.unsafe_load[width=_LANES, alignment=HVX_VECTOR_SIZE](c)
        sum_sq = sum_sq + x * x
    var inv_rms = Float32(1) / sqrt(
        sum_sq.reduce_add() / Float32(head_dim) + epsilon
    )
    for c in range(0, head_dim, _HALF_LANES):
        var gate = _widen_f16(
            gate16.unsafe_load[width=_HALF_LANES, alignment=HVX_VECTOR_SIZE](c)
        )
        var halves = StaticTuple[_F32x, 2]()
        comptime for half in range(2):
            var offset = c + half * _LANES
            var x = values.unsafe_load[width=_LANES, alignment=HVX_VECTOR_SIZE](
                offset
            )
            var w = weight.unsafe_load[width=_LANES, alignment=HVX_VECTOR_SIZE](
                offset
            )
            halves[half] = (
                (x * inv_rms)
                * w
                * _sigmoid(gate.slice[_LANES, offset=half * _LANES]())
            )
        normed.unsafe_store[alignment=HVX_VECTOR_SIZE](
            c, halves[0].join(halves[1]).cast[.float16]()
        )


@fieldwise_init
struct _StateUnit(TrivialRegisterPassable):
    """`vectors` value vectors from column `column` of one (sequence, head)
    of the group: sequence `seq` of the group, local head `head`."""

    var seq: Int
    var head: Int
    var column: Int
    var vectors: Int


@inline(.always)
def _state_unit(
    unit: Int,
    local_heads: Int,
    seq_head_count: Int,
    vectors_per_unit: Int,
    head_vectors: Int,
) -> _StateUnit:
    """Unit `unit` over `seq_head_count` (sequence, head) pairs, column-block
    major: consecutive units, which one thread takes, are the same column
    block of different pairs."""
    var seq_head = unit % seq_head_count
    var first_vector = (unit // seq_head_count) * vectors_per_unit
    return _StateUnit(
        seq_head // local_heads,
        seq_head % local_heads,
        first_vector * _LANES,
        min(vectors_per_unit, head_vectors - first_vector),
    )


@inline(.never)
def kda_decode_core_body[
    num_cores: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    raw_gate: Pointer[Float16, MutUnsafeAnyOrigin],
    beta_logits: Pointer[Float16, MutUnsafeAnyOrigin],
    out_gate: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_weight: Pointer[Float32, MutUnsafeAnyOrigin],
    decay_rate: Pointer[Float32, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float32, MutUnsafeAnyOrigin],
    norm_weight: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    state_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    num_heads: Int,
    head_dim: Int,
    batch: Int,
    query_scale: Float32,
    epsilon: Float32,
):
    """One core's (sequence, head) pairs; see the module docstring.

    `query_scale` is `1 / sqrt(head_dim)` rounded once from float64 on the
    host: runtime float64 arithmetic faults the NSP.
    """
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS
    if num_heads == 0 or batch == 0:
        return

    var heads: Tuple[Int, Int]
    var seqs: Tuple[Int, Int]
    if num_cores >= num_heads:
        var head = 0
        while split_range(head, num_cores, num_heads)[1] <= core:
            head += 1
        var head_cores = split_range(head, num_cores, num_heads)
        heads = (head, head + 1)
        seqs = split_range(
            core - head_cores[0], batch, head_cores[1] - head_cores[0]
        )
    else:
        heads = split_range(core, num_heads, num_cores)
        seqs = (0, batch)
    var local_heads = heads[1] - heads[0]
    if local_heads <= 0 or seqs[1] <= seqs[0]:
        return

    var head_vectors = head_dim // _LANES
    var qkv_width = num_heads * head_dim
    var channels = _PARTS * qkv_width
    var window_floats = _WINDOW * head_dim
    # A (sequence, head)'s three window blocks, q, k and v, are adjacent.
    var pair_window_floats = _PARTS * window_floats
    var state_floats = head_dim * head_dim

    var fixed_bytes = (
        num_heads
        + head_dim
        + local_heads * head_dim
        + 2 * local_heads * _PARTS * head_dim * KERNEL_SIZE
    ) * _F32_BYTES
    var pair_bytes = (
        state_floats * _F32_BYTES
        + _PARTS * head_dim * (_F16_BYTES + 2 * _F32_BYTES)
        + 3 * pair_window_floats * _F32_BYTES
        + head_dim * (3 * _F16_BYTES + 2 * _F32_BYTES)
        + _TOKEN_SCALARS * _F32_BYTES
    )
    var seq_bytes = (
        local_heads * pair_bytes
        + num_heads * (_F16_BYTES + _F32_BYTES)
        + _HALF_LANES * (_F16_BYTES + _F32_BYTES)
    )
    var capacity = max(
        1,
        min(
            seqs[1] - seqs[0],
            (DRAGONFLY_VTCM_BYTES - _VTCM_SLACK - fixed_bytes) // seq_bytes,
        ),
    )
    var beta_floats = ceildiv(capacity * num_heads, _HALF_LANES) * _HALF_LANES

    var vtcm = VTCMAllocator()
    var decay_rate_v = vtcm.alloc[Float32](num_heads)
    var norm_weight_v = vtcm.alloc[Float32](head_dim)
    var dt_bias_v = vtcm.alloc[Float32](local_heads * head_dim)
    # `[local head, part, channel, tap]` as the weight sits, and dealt to
    # `[local head, part, tap, channel]`.
    var weight_v = vtcm.alloc[Float32](
        local_heads * _PARTS * head_dim * KERNEL_SIZE
    )
    var taps_v = vtcm.alloc[Float32](
        local_heads * _PARTS * KERNEL_SIZE * head_dim
    )
    # `[local head, part, sequence, channel]`; the conv output holds q, k and
    # v after `silu`, the recurrence's operands.
    var block_floats = capacity * head_dim
    var x16_v = vtcm.alloc[Float16](local_heads * _PARTS * block_floats)
    var x32_v = vtcm.alloc[Float32](local_heads * _PARTS * block_floats)
    var conv_out_v = vtcm.alloc[Float32](local_heads * _PARTS * block_floats)
    # `[sequence, local head, part, ...]`: windows as the pool holds them
    # (channel major), the same dealt to tap rows, and the new windows.
    var pool_in_v = vtcm.alloc[Float32](
        capacity * local_heads * pair_window_floats
    )
    var hist_v = vtcm.alloc[Float32](
        capacity * local_heads * pair_window_floats
    )
    var pool_out_v = vtcm.alloc[Float32](
        capacity * local_heads * pair_window_floats
    )
    # `[local head, sequence, channel]`.
    var gate16_v = vtcm.alloc[Float16](local_heads * block_floats)
    var alpha_v = vtcm.alloc[Float32](local_heads * block_floats)
    var out_gate16_v = vtcm.alloc[Float16](local_heads * block_floats)
    var out_v = vtcm.alloc[Float32](local_heads * block_floats)
    var normed16_v = vtcm.alloc[Float16](local_heads * block_floats)
    var beta16_v = vtcm.alloc[Float16](beta_floats)
    var beta_v = vtcm.alloc[Float32](beta_floats)
    var scalars_v = vtcm.alloc[Float32](local_heads * capacity * _TOKEN_SCALARS)
    # `[sequence, local head, key, value]`.
    var state_v = vtcm.alloc[Float32](capacity * local_heads * state_floats)

    var head_bytes = head_dim * _F32_BYTES
    var conv_units = local_heads * _PARTS * head_vectors
    var my_conv_units = split_range(Int(tid), conv_units, NUM_COMPUTE_THREADS)

    var g0 = seqs[0]
    while g0 < seqs[1]:
        var g1 = min(seqs[1], g0 + capacity)
        var n = g1 - g0
        var first_group = g0 == seqs[0]

        if tid == DMA_THREAD:
            if first_group:
                _submit_bytes(
                    tid,
                    decay_rate.unsafe_bitcast[UInt8](),
                    num_heads * _F32_BYTES,
                    decay_rate_v.unsafe_bitcast[UInt8](),
                )
                _submit_bytes(
                    tid,
                    norm_weight.unsafe_bitcast[UInt8](),
                    head_bytes,
                    norm_weight_v.unsafe_bitcast[UInt8](),
                )
            for lh in range(local_heads):
                var h = heads[0] + lh
                if first_group:
                    _submit_bytes(
                        tid,
                        dt_bias.unsafe_offset(h * head_dim).unsafe_bitcast[
                            UInt8
                        ](),
                        head_bytes,
                        dt_bias_v.unsafe_offset(lh * head_dim).unsafe_bitcast[
                            UInt8
                        ](),
                    )
                    _submit_rows(
                        tid,
                        conv_weight.unsafe_offset(
                            h * head_dim * KERNEL_SIZE
                        ).unsafe_bitcast[UInt8](),
                        weight_v.unsafe_offset(
                            lh * _PARTS * head_dim * KERNEL_SIZE
                        ).unsafe_bitcast[UInt8](),
                        _PARTS,
                        head_dim * KERNEL_SIZE * _F32_BYTES,
                        head_dim * KERNEL_SIZE * _F32_BYTES,
                        qkv_width * KERNEL_SIZE * _F32_BYTES,
                    )
                var token_offset = g0 * qkv_width + h * head_dim
                var sources = StaticTuple[
                    Pointer[Float16, MutUnsafeAnyOrigin], _PARTS
                ](q, k, v)
                comptime for part in range(_PARTS):
                    _submit_rows(
                        tid,
                        sources[part]
                        .unsafe_offset(token_offset)
                        .unsafe_bitcast[UInt8](),
                        x16_v.unsafe_offset(
                            (lh * _PARTS + part) * block_floats
                        ).unsafe_bitcast[UInt8](),
                        n,
                        head_dim * _F16_BYTES,
                        head_dim * _F16_BYTES,
                        qkv_width * _F16_BYTES,
                    )
                _submit_rows(
                    tid,
                    raw_gate.unsafe_offset(token_offset).unsafe_bitcast[
                        UInt8
                    ](),
                    gate16_v.unsafe_offset(lh * block_floats).unsafe_bitcast[
                        UInt8
                    ](),
                    n,
                    head_dim * _F16_BYTES,
                    head_dim * _F16_BYTES,
                    qkv_width * _F16_BYTES,
                )
                _submit_rows(
                    tid,
                    out_gate.unsafe_offset(token_offset).unsafe_bitcast[
                        UInt8
                    ](),
                    out_gate16_v.unsafe_offset(
                        lh * block_floats
                    ).unsafe_bitcast[UInt8](),
                    n,
                    head_dim * _F16_BYTES,
                    head_dim * _F16_BYTES,
                    qkv_width * _F16_BYTES,
                )
            _submit_bytes(
                tid,
                beta_logits.unsafe_offset(g0 * num_heads).unsafe_bitcast[
                    UInt8
                ](),
                n * num_heads * _F16_BYTES,
                beta16_v.unsafe_bitcast[UInt8](),
            )
            for s in range(n):
                var slot = Int(slot_idx.unsafe_load(g0 + s))
                for lh in range(local_heads):
                    # The head's q, k and v windows, one third of the
                    # channels apart.
                    _submit_rows(
                        tid,
                        conv_pool.unsafe_offset(
                            (slot * channels + (heads[0] + lh) * head_dim)
                            * _WINDOW
                        ).unsafe_bitcast[UInt8](),
                        pool_in_v.unsafe_offset(
                            (s * local_heads + lh) * pair_window_floats
                        ).unsafe_bitcast[UInt8](),
                        _PARTS,
                        window_floats * _F32_BYTES,
                        window_floats * _F32_BYTES,
                        qkv_width * _WINDOW * _F32_BYTES,
                    )
            _ = hexagon_dm_wait()

        # Each compute thread moves the state of its own units on its own DMA
        # queue: the loads stream while the inputs land and the conv runs.
        # Pairs share broadcasts but halve the units, so they pay only when
        # singles would leave no thread idle. The column blocks of one state
        # land on different threads, so its rows' parts move on parallel
        # queues rather than one after the other on one.
        var seq_head_count = n * local_heads
        var pair_columns = seq_head_count * head_vectors > NUM_COMPUTE_THREADS
        var vectors_per_unit = 2 if pair_columns else 1
        var units_per_head = ceildiv(head_vectors, vectors_per_unit)
        var my_units = split_range(
            Int(tid), seq_head_count * units_per_head, NUM_COMPUTE_THREADS
        )
        var has_units = is_compute and my_units[1] > my_units[0]
        var first_unit_handle: UInt32 = 0
        var all_units_handle: UInt32 = 0
        if has_units:
            for unit in range(my_units[0], my_units[1]):
                var su = _state_unit(
                    unit,
                    local_heads,
                    seq_head_count,
                    vectors_per_unit,
                    head_vectors,
                )
                var is_first = unit == my_units[0]
                var is_last = unit == my_units[1] - 1
                var slot = Int(slot_idx.unsafe_load(g0 + su.seq))
                var handle = DMAOps.submit_2d_region(
                    tid,
                    state_pool.unsafe_offset(
                        (slot * num_heads + heads[0] + su.head) * state_floats
                        + su.column
                    ).unsafe_bitcast[UInt8](),
                    state_v.unsafe_offset(
                        (su.seq * local_heads + su.head) * state_floats
                        + su.column
                    ).unsafe_bitcast[UInt8](),
                    UInt32(head_dim),
                    UInt32(su.vectors * _LANES * _F32_BYTES),
                    UInt32(head_bytes),
                    UInt32(head_bytes),
                    is_first or is_last,
                    True,
                    0,
                )
                if is_first:
                    first_unit_handle = handle
                if is_last:
                    all_units_handle = handle
        sync_threads(tid)
        glm53_stamp(ST_KC_LOAD)

        if is_compute:
            for unit in range(my_conv_units[0], my_conv_units[1]):
                var block = unit // head_vectors
                var lh = block // _PARTS
                var part = block % _PARTS
                var block_offset = block * block_floats
                var window_offset = (lh * _PARTS + part) * window_floats
                _conv_vector(
                    x16_v.unsafe_offset(block_offset),
                    x32_v.unsafe_offset(block_offset),
                    conv_out_v.unsafe_offset(block_offset),
                    weight_v.unsafe_offset(block * head_dim * KERNEL_SIZE),
                    taps_v.unsafe_offset(block * KERNEL_SIZE * head_dim),
                    hist_v.unsafe_offset(window_offset),
                    pool_in_v.unsafe_offset(window_offset),
                    pool_out_v.unsafe_offset(window_offset),
                    gate16_v.unsafe_offset(lh * block_floats),
                    alpha_v.unsafe_offset(lh * block_floats),
                    unit % head_vectors,
                    n,
                    head_dim,
                    local_heads * pair_window_floats,
                    first_group,
                    part == 1,
                )
            var beta_blocks = split_range(
                Int(tid),
                ceildiv(n * num_heads, _HALF_LANES),
                NUM_COMPUTE_THREADS,
            )
            if beta_blocks[1] > beta_blocks[0]:
                _widen_blocks(beta16_v, beta_v, beta_blocks[0], beta_blocks[1])
        sync_threads(tid)
        glm53_stamp(ST_KC_CONV)

        if tid == DMA_THREAD:
            for s in range(n):
                var slot = Int(slot_idx.unsafe_load(g0 + s))
                for lh in range(local_heads):
                    _submit_rows(
                        tid,
                        pool_out_v.unsafe_offset(
                            (s * local_heads + lh) * pair_window_floats
                        ).unsafe_bitcast[UInt8](),
                        conv_pool.unsafe_offset(
                            (slot * channels + (heads[0] + lh) * head_dim)
                            * _WINDOW
                        ).unsafe_bitcast[UInt8](),
                        _PARTS,
                        window_floats * _F32_BYTES,
                        qkv_width * _WINDOW * _F32_BYTES,
                        window_floats * _F32_BYTES,
                    )
        elif is_compute:
            var my_seq_heads = split_range(
                Int(tid), seq_head_count, NUM_COMPUTE_THREADS
            )
            for seq_head in range(my_seq_heads[0], my_seq_heads[1]):
                var s = seq_head // local_heads
                var lh = seq_head % local_heads
                var h = heads[0] + lh
                _prepare_tokens(
                    conv_out_v.unsafe_offset(lh * _PARTS * block_floats),
                    conv_out_v.unsafe_offset((lh * _PARTS + 1) * block_floats),
                    alpha_v.unsafe_offset(lh * block_floats),
                    dt_bias_v.unsafe_offset(lh * head_dim),
                    beta_v,
                    scalars_v.unsafe_offset(lh * capacity * _TOKEN_SCALARS),
                    decay_rate_v.unsafe_load(h),
                    query_scale,
                    s,
                    s + 1,
                    head_dim,
                    num_heads,
                    h,
                )
        sync_threads(tid)
        glm53_stamp(ST_KC_PREP)

        if has_units:
            var store_handle: UInt32 = 0
            for unit in range(my_units[0], my_units[1]):
                var su = _state_unit(
                    unit,
                    local_heads,
                    seq_head_count,
                    vectors_per_unit,
                    head_vectors,
                )
                if unit == my_units[0]:
                    _ = DMAOps.wait(first_unit_handle)
                elif unit == my_units[0] + 1:
                    _ = DMAOps.wait(all_units_handle)
                var unit_state = state_v.unsafe_offset(
                    (su.seq * local_heads + su.head) * state_floats + su.column
                )
                var head_qkv = conv_out_v.unsafe_offset(
                    su.head * _PARTS * block_floats
                )
                if su.vectors == 2:
                    _recurrence_columns[2](
                        unit_state,
                        head_qkv,
                        head_qkv.unsafe_offset(block_floats),
                        alpha_v.unsafe_offset(su.head * block_floats),
                        head_qkv.unsafe_offset(2 * block_floats),
                        out_v.unsafe_offset(su.head * block_floats),
                        scalars_v.unsafe_offset(
                            su.head * capacity * _TOKEN_SCALARS
                        ),
                        su.seq,
                        su.seq + 1,
                        head_dim,
                        head_dim,
                        su.column,
                    )
                else:
                    _recurrence_columns[1](
                        unit_state,
                        head_qkv,
                        head_qkv.unsafe_offset(block_floats),
                        alpha_v.unsafe_offset(su.head * block_floats),
                        head_qkv.unsafe_offset(2 * block_floats),
                        out_v.unsafe_offset(su.head * block_floats),
                        scalars_v.unsafe_offset(
                            su.head * capacity * _TOKEN_SCALARS
                        ),
                        su.seq,
                        su.seq + 1,
                        head_dim,
                        head_dim,
                        su.column,
                    )
                var slot = Int(slot_idx.unsafe_load(g0 + su.seq))
                store_handle = DMAOps.submit_2d_region(
                    tid,
                    unit_state.unsafe_bitcast[UInt8](),
                    state_pool.unsafe_offset(
                        (slot * num_heads + heads[0] + su.head) * state_floats
                        + su.column
                    ).unsafe_bitcast[UInt8](),
                    UInt32(head_dim),
                    UInt32(su.vectors * _LANES * _F32_BYTES),
                    UInt32(head_bytes),
                    UInt32(head_bytes),
                    unit == my_units[1] - 1,
                    True,
                    0,
                )
            _ = DMAOps.wait(store_handle)
        sync_threads(tid)
        glm53_stamp(ST_KC_RECUR)

        if is_compute:
            var my_seq_heads = split_range(
                Int(tid), seq_head_count, NUM_COMPUTE_THREADS
            )
            for seq_head in range(my_seq_heads[0], my_seq_heads[1]):
                var row = (seq_head % local_heads) * block_floats + (
                    seq_head // local_heads
                ) * head_dim
                _gated_rms_norm(
                    out_v.unsafe_offset(row),
                    out_gate16_v.unsafe_offset(row),
                    norm_weight_v,
                    normed16_v.unsafe_offset(row),
                    head_dim,
                    epsilon,
                )
        sync_threads(tid)
        glm53_stamp(ST_KC_NORM)

        # The next group's loads are submitted after this wait, so nothing
        # they overwrite is still being stored.
        if tid == DMA_THREAD:
            for lh in range(local_heads):
                _submit_rows(
                    tid,
                    normed16_v.unsafe_offset(lh * block_floats).unsafe_bitcast[
                        UInt8
                    ](),
                    output.unsafe_offset(
                        g0 * qkv_width + (heads[0] + lh) * head_dim
                    ).unsafe_bitcast[UInt8](),
                    n,
                    head_dim * _F16_BYTES,
                    qkv_width * _F16_BYTES,
                    head_dim * _F16_BYTES,
                )
            _ = hexagon_dm_wait()
        glm53_stamp(ST_KC_STORE)
        g0 = g1


def kda_decode_core_kernel[
    num_cores: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    raw_gate: Pointer[Float16, MutUnsafeAnyOrigin],
    beta_logits: Pointer[Float16, MutUnsafeAnyOrigin],
    out_gate: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_weight: Pointer[Float32, MutUnsafeAnyOrigin],
    decay_rate: Pointer[Float32, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float32, MutUnsafeAnyOrigin],
    norm_weight: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    state_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    num_heads: Int,
    head_dim: Int,
    batch: Int,
    query_scale: Float32,
    epsilon: Float32,
):
    """Launches `kda_decode_core_body`."""
    kda_decode_core_body[num_cores](
        q,
        k,
        v,
        raw_gate,
        beta_logits,
        out_gate,
        conv_weight,
        decay_rate,
        dt_bias,
        norm_weight,
        conv_pool,
        state_pool,
        slot_idx,
        output,
        num_heads,
        head_dim,
        batch,
        query_scale,
        epsilon,
    )


def kda_decode_core[
    num_cores: Int = DRAGONFLY_NUM_CORES
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    raw_gate: Pointer[Float16, MutUnsafeAnyOrigin],
    beta_logits: Pointer[Float16, MutUnsafeAnyOrigin],
    out_gate: Pointer[Float16, MutUnsafeAnyOrigin],
    conv_weight: Pointer[Float32, MutUnsafeAnyOrigin],
    decay_rate: Pointer[Float32, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float32, MutUnsafeAnyOrigin],
    norm_weight: Pointer[Float32, MutUnsafeAnyOrigin],
    conv_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    state_pool: Pointer[Float32, MutUnsafeAnyOrigin],
    slot_idx: Pointer[UInt32, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    num_heads: Int,
    head_dim: Int,
    batch: Int,
    epsilon: Float32,
    ctx: DeviceContext,
) raises:
    """Launches `kda_decode_core_kernel` over `num_cores` NSPs."""
    comptime assert _HALF_LANES * _F16_BYTES == HVX_VECTOR_SIZE
    if head_dim % _HALF_LANES != 0:
        raise Error(
            "attention.glm53.kda.decode_core: head_dim must be a multiple of ",
            _HALF_LANES,
        )
    comptime func = kda_decode_core_kernel[num_cores]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        q,
        k,
        v,
        raw_gate,
        beta_logits,
        out_gate,
        conv_weight,
        decay_rate,
        dt_bias,
        norm_weight,
        conv_pool,
        state_pool,
        slot_idx,
        output,
        num_heads,
        head_dim,
        batch,
        Float32(1.0 / sqrt(Float64(head_dim))),
        epsilon,
    )


@always_inline
def _ptr[
    dtype: DType, rank: Int
](t: Some[Tensor]) -> Pointer[Scalar[dtype], MutUnsafeAnyOrigin]:
    comptime assert conforms_to(type_of(t), TileTensorable)
    comptime assert type_of(t).rank == rank
    return (
        t.to_tile_tensor[dtype]()
        .as_unsafe_any_origin()
        .unsafe_ptr()
        .unsafe_mut_cast[True]()
    )


@extensibility.register("attention.glm53.kda.decode_core", DRAGONFLY)
struct Glm53KdaDecodeCore:
    """One KDA decode step from the projections to `o_proj`'s input.

    One token per sequence. Output `normed [batch, heads * head_dim]` fp16.
    Values: `q`, `k`, `v`, `raw_gate` (`f_b_proj`), `out_gate` (`g_b_proj`)
    `[batch, heads * head_dim]` and `beta_logits [batch, heads]`, all fp16 as
    the projections produce them; `conv_weight [3 * heads * head_dim, 4]`,
    `decay_rate [heads]` (`exp(A_log)`), `dt_bias [heads, head_dim]`,
    `norm_weight [head_dim]`, all fp32; `conv_pool [rows, 3 * heads *
    head_dim, 3]` and `state_pool [rows, heads, head_dim, head_dim]` (key axis
    first), fp32, mutated at the named rows; `slot_idx [batch]` uint32.
    Parameter `epsilon`: the output norm's.
    """

    @staticmethod
    def execute[
        epsilon: Float32 = 1e-5,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        raw_gate: Some[Input & Tensor],
        beta_logits: Some[Input & Tensor],
        out_gate: Some[Input & Tensor],
        conv_weight: Some[Input & Tensor],
        decay_rate: Some[Input & Tensor],
        dt_bias: Some[Input & Tensor],
        norm_weight: Some[Input & Tensor],
        conv_pool: Some[MutableInput & Tensor],
        state_pool: Some[MutableInput & Tensor],
        slot_idx: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "attention.glm53.kda.decode_core"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var batch = Int(slot_idx.shape()[0].value())
        var num_heads = Int(decay_rate.shape()[0].value())
        var head_dim = Int(norm_weight.shape()[0].value())
        var qkv_width = num_heads * head_dim
        if (
            Int(q.shape()[0].value()) != batch
            or Int(q.shape()[1].value()) != qkv_width
            or Int(k.shape()[0].value()) != batch
            or Int(k.shape()[1].value()) != qkv_width
            or Int(v.shape()[0].value()) != batch
            or Int(v.shape()[1].value()) != qkv_width
            or Int(raw_gate.shape()[0].value()) != batch
            or Int(raw_gate.shape()[1].value()) != qkv_width
            or Int(out_gate.shape()[0].value()) != batch
            or Int(out_gate.shape()[1].value()) != qkv_width
            or Int(output.shape()[0].value()) != batch
            or Int(output.shape()[1].value()) != qkv_width
        ):
            raise Error(
                name,
                (
                    ": q, k, v, raw_gate, out_gate and the output must be"
                    " [batch, heads * head_dim], one token per sequence"
                ),
            )
        if (
            Int(beta_logits.shape()[0].value()) != batch
            or Int(beta_logits.shape()[1].value()) != num_heads
        ):
            raise Error(name, ": beta_logits must be [batch, heads]")
        if (
            Int(conv_weight.shape()[0].value()) != 3 * qkv_width
            or Int(conv_weight.shape()[1].value()) != KERNEL_SIZE
        ):
            raise Error(
                name,
                ": conv_weight must be [3 * heads * head_dim, ",
                KERNEL_SIZE,
                "]",
            )
        if (
            Int(dt_bias.shape()[0].value()) != num_heads
            or Int(dt_bias.shape()[1].value()) != head_dim
        ):
            raise Error(name, ": dt_bias must be [heads, head_dim]")
        if (
            Int(conv_pool.shape()[1].value()) != 3 * qkv_width
            or Int(conv_pool.shape()[2].value()) != _WINDOW
        ):
            raise Error(
                name, ": conv_pool must be [rows, 3 * heads * head_dim, 3]"
            )
        if (
            Int(state_pool.shape()[1].value()) != num_heads
            or Int(state_pool.shape()[2].value()) != head_dim
            or Int(state_pool.shape()[3].value()) != head_dim
        ):
            raise Error(
                name, ": state_pool must be [rows, heads, head_dim, head_dim]"
            )
        kda_decode_core(
            _ptr[.float16, 2](q),
            _ptr[.float16, 2](k),
            _ptr[.float16, 2](v),
            _ptr[.float16, 2](raw_gate),
            _ptr[.float16, 2](beta_logits),
            _ptr[.float16, 2](out_gate),
            _ptr[.float32, 2](conv_weight),
            _ptr[.float32, 1](decay_rate),
            _ptr[.float32, 2](dt_bias),
            _ptr[.float32, 1](norm_weight),
            _ptr[.float32, 3](conv_pool),
            _ptr[.float32, 4](state_pool),
            _ptr[.uint32, 1](slot_idx),
            _ptr[.float16, 2](output),
            num_heads,
            head_dim,
            batch,
            epsilon,
            ctx,
        )
