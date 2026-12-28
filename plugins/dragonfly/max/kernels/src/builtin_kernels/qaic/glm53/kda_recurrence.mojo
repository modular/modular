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
"""`attention.glm53.kda.recurrence`: KDA's gated delta rule over a state pool.

Target: AI100 (aic100); nothing here is aic100-specific beyond the thread
counts `qaic_max.target` supplies.

The oracle is `forget_gate` (bounded form) and `recurrence` in
`max/tests/integration/architectures/glm5_next/kda/torch_reference.py`; the
operands mirror the GPU's `kda_decode` (`max/python/max/nn/_graph_ops/state_space/
kimi_delta.py`) with GLM's settings fixed: `gate_mode="safe"` with lower bound
-5, `beta_mode="logits"`, `state_layout="K_FIRST"`. Per token and head, in
fp32 as `Kernels/lib/kda/recurrent.mojo` arranges it:

```text
alpha[k]  = exp(-5 * sigmoid(decay_rate[h] * (raw_gate[k] + dt_bias[h, k])))
q_factor  = rsqrt(sum q^2 + 1e-6) / sqrt(head_dim)
k_inv     = rsqrt(sum k^2 + 1e-6)
S[k, v]  *= alpha[k]
delta[v]  = sigmoid(beta_logit) * (v[v] - k_inv * sum_k S[k, v] k[k])
S[k, v]  += k[k] * k_inv * delta[v]
out[v]    = q_factor * sum_k S[k, v] q[k]
```

with `decay_rate = exp(A_log)`, a per-head constant the model computes once
when it loads the weights.
With `a_log` the operand is `A_log` itself, and the kernel takes its `exp`,
as the stock `kda_decode` op hands it over.

Prefill and decode are the same loop: every sequence of the ragged batch is
walked token by token from its pool row, so a T-token prefill runs exactly the
recurrence the oracle does, and the pool row ends as the oracle's final state.
The state stays fp32 from pool to pool.

Value columns are independent, so each NSP owns a contiguous run of whole
HVX vectors (32 fp32 columns) of the `heads x head_dim` value columns (64
columns of one head at GLM's TP8 width on 16 NSPs), and a compute thread
walks one (sequence, vector) unit at a time: state row `S[k, v0:v0 + 32]` is
contiguous, so both passes of a token are one vector operation per key row
with `alpha[k]`, `k[k]` and `q[k]` broadcast. Each unit keeps the oracle's
per-column summation order over the key rows.

Consecutive sequences whose tokens fit one tile, up to `_MAX_GROUP_SEQUENCES`
of them, form a group (a decode batch is one group). The DMA thread stages
the group's tokens in one round of DMAs, issued together and waited once.
Each compute thread moves the state of its own units on its own DMA queue:
the loads stream while the threads turn each staged token's gate into
`alpha` and its norms into scalars, a thread's later units load while it
computes its first, and a finished unit stores while it computes the rest.
A longer sequence is a group of its own, walked tile by tile with its state
resident in VTCM, fp32.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from std.math import ceildiv, exp, iota, sqrt
from std.memory import bitcast
from std.sys.intrinsics import llvm_intrinsic
from std.utils import StaticTuple

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import sync_threads
from qaic_max.target import npu_core_idx, npu_thread_idx
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..softmax.exp import exp_approx_fp32, rcp_approx_fp32
from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES
from qaic_max.dma import DMAOps
from .common import (
    DMA_THREAD,
    NUM_COMPUTE_THREADS,
    largest_power_of_two_within,
    rsqrt_f32,
    split_range,
)

comptime GATE_LOWER_BOUND: Float32 = -5.0
"""GLM-5.3-Flash's `linear_attn_config.gate_lower_bound`; the GPU's
`KDA_GATE_LOWER_BOUND` for `gate_mode="safe"`."""

comptime L2NORM_EPS: Float32 = 1e-6
"""Added under the root of the q and k norms, as the oracle's `l2norm`."""

comptime _GLM_HEAD_BYTES: Int = 128 * _F32_BYTES
"""One fp32 head of GLM-5.3-Flash's KDA, 128 wide."""

comptime _TILE_TOKENS: Int = largest_power_of_two_within(
    DRAGONFLY_VTCM_BYTES // 8, 5 * _GLM_HEAD_BYTES
)
"""Tokens staged per tile: as many as fit an eighth of VTCM with q, k, gate,
v and out at 512 B each per head (256, 640 KiB, on aic100; 512 on aic200)."""

comptime _GLM_VALUE_COLUMNS: Int = 1024
"""GLM-5.3-Flash's KDA value columns per device at TP8: 8 heads of 128."""

comptime _GLM_STATE_BYTES: Int = (
    _GLM_HEAD_BYTES * min(128, _GLM_VALUE_COLUMNS // DRAGONFLY_NUM_CORES)
)
"""One sequence's fp32 state over an NSP's value columns at GLM's width."""

comptime _MAX_GROUP_SEQUENCES: Int = largest_power_of_two_within(
    DRAGONFLY_VTCM_BYTES // 16, _GLM_STATE_BYTES
)
"""States resident at once: a decode batch up to this size moves every state
in a single round of DMAs. As many as fit a sixteenth of VTCM at GLM's width:
16 on aic100 (64 columns each, 512 KiB) and on aic200 (128 columns, 1 MiB)."""

comptime _F32_BYTES: Int = 4
comptime _LANES: Int = 32
"""fp32 lanes of one HVX vector; `head_dim` must be a multiple."""
comptime _VECTOR_BYTES: Int = _LANES * _F32_BYTES
comptime _TOKEN_SCALARS: Int = 3
"""Per staged token: q factor, k inverse norm, beta."""

comptime _F32x = SIMD[.float32, _LANES]
comptime _I32x = SIMD[.int32, _LANES]


@__llvm_metadata(`llvm.hexagon_hvx`)
def _prepare_tokens(
    q_v: Pointer[Float32, MutUnsafeAnyOrigin],
    k_v: Pointer[Float32, MutUnsafeAnyOrigin],
    alpha: Pointer[Float32, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float32, MutUnsafeAnyOrigin],
    beta_v: Pointer[Float32, MutUnsafeAnyOrigin],
    scalars_v: Pointer[Float32, MutUnsafeAnyOrigin],
    decay_rate: Float32,
    query_scale: Float32,
    first_token: Int,
    last_token: Int,
    head_dim: Int,
    num_heads: Int,
    head: Int,
):
    """Turns staged raw gates into `alpha` in place and writes each token's
    q factor, k inverse norm and beta, one HVX vector of channels at a time.

    The `hexagon_hvx` attribute keeps it out of the unmarked kernel, so only
    the compute threads, which hold HVX contexts, run vector code.
    """
    for t in range(first_token, last_token):
        var q_sq = _F32x(0)
        var k_sq = _F32x(0)
        for kd in range(0, head_dim, _LANES):
            var i = t * head_dim + kd
            var pre = alpha.unsafe_load[width=_LANES, alignment=_VECTOR_BYTES](
                i
            ) + dt_bias.unsafe_load[width=_LANES, alignment=_VECTOR_BYTES](kd)
            # Sigmoids clamp their argument to [-30, 30] (an absolute error
            # under 1e-13): exp_approx_fp32 stays in range and the
            # reciprocal's argument normal.
            var gate_arg = (pre * decay_rate).clamp(-30.0, 30.0)
            var log_alpha = (
                rcp_approx_fp32(exp_approx_fp32(-gate_arg) + 1.0)
                * GATE_LOWER_BOUND
            )
            alpha.unsafe_store[alignment=_VECTOR_BYTES](
                i, exp_approx_fp32(log_alpha)
            )
            var q_lane = q_v.unsafe_load[width=_LANES, alignment=_VECTOR_BYTES](
                i
            )
            var k_lane = k_v.unsafe_load[width=_LANES, alignment=_VECTOR_BYTES](
                i
            )
            q_sq = q_sq + q_lane * q_lane
            k_sq = k_sq + k_lane * k_lane
        var s = t * _TOKEN_SCALARS
        scalars_v.unsafe_store(
            s, rsqrt_f32(q_sq.reduce_add() + L2NORM_EPS) * query_scale
        )
        scalars_v.unsafe_store(s + 1, rsqrt_f32(k_sq.reduce_add() + L2NORM_EPS))
        var beta_arg = beta_v.unsafe_load(t * num_heads + head).clamp(
            -30.0, 30.0
        )
        scalars_v.unsafe_store(
            s + 2, rcp_approx_fp32(exp_approx_fp32(-beta_arg) + 1.0)
        )


comptime _PAIR_UNROLL_LANES: Int = 8
"""Key rows unrolled per step for a pair of vectors. Unrolling a whole
vector's 32, as a single vector does, lets the scheduler hoist every
broadcast, and two vectors' worth spills past the 32 HVX registers."""


@inline(.always)
def _rotate_lanes(vec: _F32x, lanes: Int) -> _F32x:
    """`vec` with lane `lanes` moved to the front (`vror`)."""
    return bitcast[.float32, _LANES](
        llvm_intrinsic[
            "llvm.hexagon.V6.vror.128B", _I32x, has_side_effect=False
        ](bitcast[.int32, _LANES](vec), Int32(lanes * _F32_BYTES))
    )


@inline(.always)
def _broadcast_lane[lane: Int](vec: _F32x) -> _F32x:
    """Lane `lane` of `vec` in every lane, on the permute unit.

    A scalar load from VTCM and a `vsplat` per key row is slow, because it
    round-trips through memory; a `vror` bringing the lane to the front and a
    fixed `vdelta` replicating the first word keep the operand in registers.
    """
    # Control byte i = i & ~3: output byte i takes input byte i & 3.
    comptime replicate_first_word = bitcast[.int32, _LANES](
        iota[.uint8, _VECTOR_BYTES]() & SIMD[.uint8, _VECTOR_BYTES](0xFC)
    )
    var front = vec
    comptime if lane != 0:
        front = _rotate_lanes(vec, lane)
    return bitcast[.float32, _LANES](
        llvm_intrinsic[
            "llvm.hexagon.V6.vdelta.128B", _I32x, has_side_effect=False
        ](bitcast[.int32, _LANES](front), replicate_first_word)
    )


@inline(.always)
def _decay_row[
    num_vectors: Int
](
    state: Pointer[Float32, MutUnsafeAnyOrigin],
    idx: Int,
    alpha_lane: _F32x,
    key_lane: _F32x,
    mut prediction: StaticTuple[_F32x, num_vectors],
):
    """Pass 1 on one key row: decays it and accumulates `S . k`."""
    comptime for j in range(num_vectors):
        var decayed = (
            state.unsafe_load[width=_LANES, alignment=_VECTOR_BYTES](
                idx + j * _LANES
            )
            * alpha_lane
        )
        state.unsafe_store[alignment=_VECTOR_BYTES](idx + j * _LANES, decayed)
        prediction[j] = prediction[j] + decayed * key_lane


@inline(.always)
def _update_row[
    num_vectors: Int
](
    state: Pointer[Float32, MutUnsafeAnyOrigin],
    idx: Int,
    key_lane: _F32x,
    query_lane: _F32x,
    key_update: StaticTuple[_F32x, num_vectors],
    mut out_raw: StaticTuple[_F32x, num_vectors],
):
    """Pass 2 on one key row: adds the rank-1 update and accumulates `S . q`."""
    comptime for j in range(num_vectors):
        var updated = (
            state.unsafe_load[width=_LANES, alignment=_VECTOR_BYTES](
                idx + j * _LANES
            )
            + key_lane * key_update[j]
        )
        state.unsafe_store[alignment=_VECTOR_BYTES](idx + j * _LANES, updated)
        out_raw[j] = out_raw[j] + updated * query_lane


@__llvm_metadata(`llvm.hexagon_hvx`)
def _recurrence_columns[
    num_vectors: Int
](
    state: Pointer[Float32, MutUnsafeAnyOrigin],
    q_v: Pointer[Float32, MutUnsafeAnyOrigin],
    k_v: Pointer[Float32, MutUnsafeAnyOrigin],
    alpha_v: Pointer[Float32, MutUnsafeAnyOrigin],
    v_v: Pointer[Float32, MutUnsafeAnyOrigin],
    out_v: Pointer[Float32, MutUnsafeAnyOrigin],
    scalars_v: Pointer[Float32, MutUnsafeAnyOrigin],
    first_token: Int,
    last_token: Int,
    head_dim: Int,
    width: Int,
    column: Int,
):
    """Walks staged tokens `[first_token, last_token)` of one sequence over
    `num_vectors` adjacent vectors of its value columns.

    `state` is the first vector's lanes in key row 0; key rows are `width`
    apart. `column` is that vector's offset in the staged `v` and `out` rows.
    The vectors share every broadcast, and their independent per-column sums
    overlap in the pipeline.
    """
    for t in range(first_token, last_token):
        var s = t * _TOKEN_SCALARS
        var query_factor = scalars_v.unsafe_load(s)
        var key_inv_norm = scalars_v.unsafe_load(s + 1)
        var beta = scalars_v.unsafe_load(s + 2)
        var row = t * head_dim
        var prediction: StaticTuple[_F32x, num_vectors] = {fill = _F32x(0)}
        for block in range(0, head_dim, _LANES):
            var alpha = alpha_v.unsafe_load[
                width=_LANES, alignment=_VECTOR_BYTES
            ](row + block)
            var key = k_v.unsafe_load[width=_LANES, alignment=_VECTOR_BYTES](
                row + block
            )
            comptime if num_vectors == 1:
                comptime for lane in range(_LANES):
                    _decay_row(
                        state,
                        (block + lane) * width,
                        _broadcast_lane[lane](alpha),
                        _broadcast_lane[lane](key),
                        prediction,
                    )
            else:
                for step in range(0, _LANES, _PAIR_UNROLL_LANES):
                    var alpha_step = _rotate_lanes(alpha, step)
                    var key_step = _rotate_lanes(key, step)
                    comptime for lane in range(_PAIR_UNROLL_LANES):
                        _decay_row(
                            state,
                            (block + step + lane) * width,
                            _broadcast_lane[lane](alpha_step),
                            _broadcast_lane[lane](key_step),
                            prediction,
                        )
        var key_update: StaticTuple[_F32x, num_vectors] = {fill = _F32x(0)}
        comptime for j in range(num_vectors):
            var delta = beta * (
                v_v.unsafe_load[width=_LANES, alignment=_VECTOR_BYTES](
                    t * width + column + j * _LANES
                )
                - prediction[j] * key_inv_norm
            )
            key_update[j] = delta * key_inv_norm
        var out_raw: StaticTuple[_F32x, num_vectors] = {fill = _F32x(0)}
        for block in range(0, head_dim, _LANES):
            var key = k_v.unsafe_load[width=_LANES, alignment=_VECTOR_BYTES](
                row + block
            )
            var query = q_v.unsafe_load[width=_LANES, alignment=_VECTOR_BYTES](
                row + block
            )
            comptime if num_vectors == 1:
                comptime for lane in range(_LANES):
                    _update_row(
                        state,
                        (block + lane) * width,
                        _broadcast_lane[lane](key),
                        _broadcast_lane[lane](query),
                        key_update,
                        out_raw,
                    )
            else:
                for step in range(0, _LANES, _PAIR_UNROLL_LANES):
                    var key_step = _rotate_lanes(key, step)
                    var query_step = _rotate_lanes(query, step)
                    comptime for lane in range(_PAIR_UNROLL_LANES):
                        _update_row(
                            state,
                            (block + step + lane) * width,
                            _broadcast_lane[lane](key_step),
                            _broadcast_lane[lane](query_step),
                            key_update,
                            out_raw,
                        )
        comptime for j in range(num_vectors):
            out_v.unsafe_store[alignment=_VECTOR_BYTES](
                t * width + column + j * _LANES, out_raw[j] * query_factor
            )


def kda_recurrence_kernel[
    num_cores: Int, a_log: Bool
](
    q: Pointer[Float32, MutUnsafeAnyOrigin],
    k: Pointer[Float32, MutUnsafeAnyOrigin],
    v: Pointer[Float32, MutUnsafeAnyOrigin],
    raw_gate: Pointer[Float32, MutUnsafeAnyOrigin],
    beta_logits: Pointer[Float32, MutUnsafeAnyOrigin],
    decay_rate: Pointer[Float32, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float32, MutUnsafeAnyOrigin],
    cu_seqlens: Pointer[Int32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
    state_indices: Pointer[Int32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    num_heads: Int,
    head_dim: Int,
    batch: Int,
    query_scale: Float32,
):
    """One NSP's value columns of every sequence; see the module docstring.

    `query_scale` is `1 / sqrt(head_dim)` rounded once from float64, computed
    on the host: runtime float64 arithmetic faults the NSP.
    """
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS

    var vectors = split_range(core, num_heads * head_dim // _LANES, num_cores)
    if vectors[1] <= vectors[0] or batch == 0:
        return
    var columns = (vectors[0] * _LANES, vectors[1] * _LANES)
    var max_width = min(head_dim, columns[1] - columns[0])

    var token_stride = num_heads * head_dim
    var token_bytes = token_stride * _F32_BYTES
    var head_bytes = head_dim * _F32_BYTES

    var vtcm = VTCMAllocator()
    var decay_rate_v = vtcm.alloc[Float32](num_heads)
    var dt_bias_v = vtcm.alloc[Float32](head_dim)
    var q_v = vtcm.alloc[Float32](_TILE_TOKENS * head_dim)
    var k_v = vtcm.alloc[Float32](_TILE_TOKENS * head_dim)
    # Holds the raw gate as staged, then `alpha` in place.
    var alpha_v = vtcm.alloc[Float32](_TILE_TOKENS * head_dim)
    var v_v = vtcm.alloc[Float32](_TILE_TOKENS * max_width)
    var out_v = vtcm.alloc[Float32](_TILE_TOKENS * max_width)
    var beta_v = vtcm.alloc[Float32](_TILE_TOKENS * num_heads)
    var scalars_v = vtcm.alloc[Float32](_TILE_TOKENS * _TOKEN_SCALARS)
    var state_elems = head_dim * max_width
    var max_states = max(
        1,
        min(
            _MAX_GROUP_SEQUENCES,
            vtcm.remaining() // (state_elems * _F32_BYTES),
        ),
    )
    var state_v = vtcm.alloc[Float32](max_states * state_elems)

    # Loads are regions of one logical copy per round: only the round's last
    # descriptor is an ordering point and carries a handle, so one wait covers
    # the round. `dt_bias` is an ordering point of its own that also covers
    # `decay_rate`, so a round with no tokens still waits for both.
    if tid == DMA_THREAD:
        _ = DMAOps.submit_2d_region(
            tid,
            decay_rate.unsafe_bitcast[UInt8](),
            decay_rate_v.unsafe_bitcast[UInt8](),
            1,
            UInt32(num_heads * _F32_BYTES),
            UInt32(num_heads * _F32_BYTES),
            UInt32(num_heads * _F32_BYTES),
            False,
            True,
            0,
        )

    var pool_row_elems = num_heads * head_dim * head_dim
    var first_head = columns[0] // head_dim
    var last_head = (columns[1] - 1) // head_dim
    for h in range(first_head, last_head + 1):
        var v0 = max(columns[0], h * head_dim) - h * head_dim
        var width = min(columns[1], (h + 1) * head_dim) - h * head_dim - v0
        var width_bytes = width * _F32_BYTES
        var head_vectors = width // _LANES
        var head_state = pool.unsafe_offset(h * head_dim * head_dim + v0)

        var dt_bias_handle: UInt32 = 0
        var dt_bias_pending = True
        if tid == DMA_THREAD:
            dt_bias_handle = DMAOps.submit_2d_region(
                tid,
                dt_bias.unsafe_offset(h * head_dim).unsafe_bitcast[UInt8](),
                dt_bias_v.unsafe_bitcast[UInt8](),
                1,
                UInt32(head_bytes),
                UInt32(head_bytes),
                UInt32(head_bytes),
                True,
                True,
                0,
            )

        var b0 = 0
        while b0 < batch:
            var group_start = Int(cu_seqlens.unsafe_load(b0))
            var b1 = b0 + 1
            while (
                b1 < batch
                and b1 - b0 < max_states
                and Int(cu_seqlens.unsafe_load(b1 + 1)) - group_start
                <= _TILE_TOKENS
            ):
                b1 += 1
            var group_end = Int(cu_seqlens.unsafe_load(b1))
            var group_size = b1 - b0
            var num_tiles = max(
                1, ceildiv(group_end - group_start, _TILE_TOKENS)
            )

            # A compute thread owns (sequence, column vectors) units for the
            # whole group and moves their state itself, on its own DMA queue:
            # its later units load while it computes the first, and its
            # finished units store while it computes the rest.
            # Pairs share broadcasts but halve the units, so they pay only
            # when singles would leave no thread idle.
            var pair_columns = group_size * head_vectors > NUM_COMPUTE_THREADS
            var vectors_per_unit = 2 if pair_columns else 1
            var units_per_sequence = ceildiv(head_vectors, vectors_per_unit)
            var my_units = split_range(
                Int(tid), group_size * units_per_sequence, NUM_COMPUTE_THREADS
            )
            var has_units = is_compute and my_units[1] > my_units[0]
            var first_unit_handle: UInt32 = 0
            var all_units_handle: UInt32 = 0

            for tile in range(num_tiles):
                var t0 = group_start + tile * _TILE_TOKENS
                var n = min(_TILE_TOKENS, group_end - t0)
                var head_offset = t0 * token_stride + h * head_dim

                if tid == DMA_THREAD and n > 0:
                    _ = DMAOps.submit_2d_region(
                        tid,
                        q.unsafe_offset(head_offset).unsafe_bitcast[UInt8](),
                        q_v.unsafe_bitcast[UInt8](),
                        UInt32(n),
                        UInt32(head_bytes),
                        UInt32(head_bytes),
                        UInt32(token_bytes),
                        False,
                        True,
                        0,
                    )
                    _ = DMAOps.submit_2d_region(
                        tid,
                        k.unsafe_offset(head_offset).unsafe_bitcast[UInt8](),
                        k_v.unsafe_bitcast[UInt8](),
                        UInt32(n),
                        UInt32(head_bytes),
                        UInt32(head_bytes),
                        UInt32(token_bytes),
                        False,
                        True,
                        0,
                    )
                    _ = DMAOps.submit_2d_region(
                        tid,
                        raw_gate.unsafe_offset(head_offset).unsafe_bitcast[
                            UInt8
                        ](),
                        alpha_v.unsafe_bitcast[UInt8](),
                        UInt32(n),
                        UInt32(head_bytes),
                        UInt32(head_bytes),
                        UInt32(token_bytes),
                        False,
                        True,
                        0,
                    )
                    _ = DMAOps.submit_2d_region(
                        tid,
                        v.unsafe_offset(head_offset + v0).unsafe_bitcast[
                            UInt8
                        ](),
                        v_v.unsafe_bitcast[UInt8](),
                        UInt32(n),
                        UInt32(width_bytes),
                        UInt32(width_bytes),
                        UInt32(token_bytes),
                        False,
                        True,
                        0,
                    )
                    var input_handle = DMAOps.submit_2d_region(
                        tid,
                        beta_logits.unsafe_offset(
                            t0 * num_heads
                        ).unsafe_bitcast[UInt8](),
                        beta_v.unsafe_bitcast[UInt8](),
                        1,
                        UInt32(n * num_heads * _F32_BYTES),
                        UInt32(n * num_heads * _F32_BYTES),
                        UInt32(n * num_heads * _F32_BYTES),
                        True,
                        True,
                        0,
                    )
                    _ = DMAOps.wait(input_handle)
                if tid == DMA_THREAD and dt_bias_pending:
                    _ = DMAOps.wait(dt_bias_handle)
                dt_bias_pending = False

                if has_units and tile == 0:
                    for unit in range(my_units[0], my_units[1]):
                        var b = b0 + unit // units_per_sequence
                        var column = (
                            (unit % units_per_sequence)
                            * vectors_per_unit
                            * _LANES
                        )
                        var unit_bytes = (
                            min(width - column, vectors_per_unit * _LANES)
                            * _F32_BYTES
                        )
                        var is_first = unit == my_units[0]
                        var is_last = unit == my_units[1] - 1
                        # K_FIRST: row `k` of this head's state is `head_dim`
                        # values wide.
                        var handle = DMAOps.submit_2d_region(
                            tid,
                            head_state.unsafe_offset(
                                Int(state_indices.unsafe_load(b))
                                * pool_row_elems
                                + column
                            ).unsafe_bitcast[UInt8](),
                            state_v.unsafe_offset(
                                (b - b0) * state_elems + column
                            ).unsafe_bitcast[UInt8](),
                            UInt32(head_dim),
                            UInt32(unit_bytes),
                            UInt32(width_bytes),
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

                if is_compute:
                    var my_tokens = split_range(
                        Int(tid), n, NUM_COMPUTE_THREADS
                    )
                    var head_rate = decay_rate_v.unsafe_load(h)
                    comptime if a_log:
                        head_rate = exp(head_rate)
                    _prepare_tokens(
                        q_v,
                        k_v,
                        alpha_v,
                        dt_bias_v,
                        beta_v,
                        scalars_v,
                        head_rate,
                        query_scale,
                        my_tokens[0],
                        my_tokens[1],
                        head_dim,
                        num_heads,
                        h,
                    )
                sync_threads(tid)

                # The recurrence proper: one unit at a time, each walking its
                # sequence's tokens in this tile.
                if has_units:
                    var is_last_tile = tile == num_tiles - 1
                    var store_handle: UInt32 = 0
                    for unit in range(my_units[0], my_units[1]):
                        var b = b0 + unit // units_per_sequence
                        var first_vector = (
                            unit % units_per_sequence
                        ) * vectors_per_unit
                        var column = first_vector * _LANES
                        var first_token = (
                            max(Int(cu_seqlens.unsafe_load(b)), t0) - t0
                        )
                        var last_token = (
                            min(Int(cu_seqlens.unsafe_load(b + 1)), t0 + n) - t0
                        )
                        var unit_state = state_v.unsafe_offset(
                            (b - b0) * state_elems + column
                        )
                        if tile == 0:
                            if unit == my_units[0]:
                                _ = DMAOps.wait(first_unit_handle)
                            elif unit == my_units[0] + 1:
                                _ = DMAOps.wait(all_units_handle)
                        var is_pair = (
                            pair_columns and first_vector + 2 <= head_vectors
                        )
                        if is_pair:
                            _recurrence_columns[2](
                                unit_state,
                                q_v,
                                k_v,
                                alpha_v,
                                v_v,
                                out_v,
                                scalars_v,
                                first_token,
                                last_token,
                                head_dim,
                                width,
                                column,
                            )
                        else:
                            _recurrence_columns[1](
                                unit_state,
                                q_v,
                                k_v,
                                alpha_v,
                                v_v,
                                out_v,
                                scalars_v,
                                first_token,
                                last_token,
                                head_dim,
                                width,
                                column,
                            )
                        if is_last_tile:
                            var unit_bytes = (
                                min(width - column, vectors_per_unit * _LANES)
                                * _F32_BYTES
                            )
                            store_handle = DMAOps.submit_2d_region(
                                tid,
                                unit_state.unsafe_bitcast[UInt8](),
                                head_state.unsafe_offset(
                                    Int(state_indices.unsafe_load(b))
                                    * pool_row_elems
                                    + column
                                ).unsafe_bitcast[UInt8](),
                                UInt32(head_dim),
                                UInt32(unit_bytes),
                                UInt32(head_bytes),
                                UInt32(width_bytes),
                                unit == my_units[1] - 1,
                                True,
                                0,
                            )
                    if is_last_tile:
                        _ = DMAOps.wait(store_handle)
                sync_threads(tid)

                # The next round's loads are submitted after this barrier and
                # the stores' waits, so nothing they overwrite is in flight.
                if tid == DMA_THREAD and n > 0:
                    _ = DMAOps.wait(
                        DMAOps.submit_2d_region(
                            tid,
                            out_v.unsafe_bitcast[UInt8](),
                            output.unsafe_offset(
                                head_offset + v0
                            ).unsafe_bitcast[UInt8](),
                            UInt32(n),
                            UInt32(width_bytes),
                            UInt32(token_bytes),
                            UInt32(width_bytes),
                            True,
                            True,
                            0,
                        )
                    )
            b0 = b1


def kda_recurrence[
    num_cores: Int = DRAGONFLY_NUM_CORES, a_log: Bool = False
](
    q: Pointer[Float32, MutUnsafeAnyOrigin],
    k: Pointer[Float32, MutUnsafeAnyOrigin],
    v: Pointer[Float32, MutUnsafeAnyOrigin],
    raw_gate: Pointer[Float32, MutUnsafeAnyOrigin],
    beta_logits: Pointer[Float32, MutUnsafeAnyOrigin],
    decay_rate: Pointer[Float32, MutUnsafeAnyOrigin],
    dt_bias: Pointer[Float32, MutUnsafeAnyOrigin],
    cu_seqlens: Pointer[Int32, MutUnsafeAnyOrigin],
    pool: Pointer[Float32, MutUnsafeAnyOrigin],
    state_indices: Pointer[Int32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    num_heads: Int,
    head_dim: Int,
    batch: Int,
    ctx: DeviceContext,
) raises:
    """Launches `kda_recurrence_kernel` over `num_cores` NSPs.

    With `a_log`, `decay_rate` holds `A_log`, and the kernel takes its `exp`.
    """
    if head_dim % _LANES != 0:
        raise Error("kda_recurrence: head_dim must be a multiple of ", _LANES)
    comptime func = kda_recurrence_kernel[num_cores, a_log]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        q,
        k,
        v,
        raw_gate,
        beta_logits,
        decay_rate,
        dt_bias,
        cu_seqlens,
        pool,
        state_indices,
        output,
        num_heads,
        head_dim,
        batch,
        Float32(1.0 / sqrt(Float64(head_dim))),
    )


@extensibility.register("attention.glm53.kda.recurrence", DRAGONFLY)
struct Glm53KdaRecurrence:
    """KDA's recurrence over a ragged batch, mutating the state pool.

    Operands are `kda_decode`'s without its leading unit axis, and with
    `decay_rate = exp(A_log)` in place of `A_log`: `output [total_tokens,
    heads, head_dim]`, `q`, `k`, `v`, `raw_gate` `[total_tokens, heads,
    head_dim]`, `beta_logits [total_tokens, heads]`, `decay_rate [heads]`,
    `dt_bias [heads, head_dim]`, `cu_seqlens [batch + 1]`, `state_pool
    [num_rows, heads, head_dim, head_dim]` K_FIRST (mutated at the named rows),
    `state_indices [batch]`.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        raw_gate: Some[Input & Tensor],
        beta_logits: Some[Input & Tensor],
        decay_rate: Some[Input & Tensor],
        dt_bias: Some[Input & Tensor],
        cu_seqlens: Some[Input & Tensor],
        state_pool: Some[MutableInput & Tensor],
        state_indices: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert conforms_to(type_of(raw_gate), TileTensorable)
        comptime assert conforms_to(type_of(beta_logits), TileTensorable)
        comptime assert conforms_to(type_of(decay_rate), TileTensorable)
        comptime assert conforms_to(type_of(dt_bias), TileTensorable)
        comptime assert conforms_to(type_of(cu_seqlens), TileTensorable)
        comptime assert conforms_to(type_of(state_pool), TileTensorable)
        comptime assert conforms_to(type_of(state_indices), TileTensorable)
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert type_of(output).dtype == .float32
        comptime assert type_of(q).dtype == .float32
        comptime assert type_of(k).dtype == .float32
        comptime assert type_of(v).dtype == .float32
        comptime assert type_of(raw_gate).dtype == .float32
        comptime assert type_of(beta_logits).dtype == .float32
        comptime assert type_of(decay_rate).dtype == .float32
        comptime assert type_of(dt_bias).dtype == .float32
        comptime assert type_of(cu_seqlens).dtype == .int32
        comptime assert type_of(state_pool).dtype == .float32
        comptime assert type_of(state_indices).dtype == .int32
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(k).rank == 3
        comptime assert type_of(v).rank == 3
        comptime assert type_of(raw_gate).rank == 3
        comptime assert type_of(beta_logits).rank == 2
        comptime assert type_of(decay_rate).rank == 1
        comptime assert type_of(dt_bias).rank == 2
        comptime assert type_of(cu_seqlens).rank == 1
        comptime assert type_of(state_pool).rank == 4
        comptime assert type_of(state_indices).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "attention.glm53.kda.recurrence: unsupported target ",
                ctx.target.device_kind_label(),
            )
        var total_tokens = Int(q.shape()[0].value())
        var num_heads = Int(q.shape()[1].value())
        var head_dim = Int(q.shape()[2].value())
        var batch = Int(state_indices.shape()[0].value())
        comptime for i in range(3):
            if (
                Int(k.shape()[i].value()) != Int(q.shape()[i].value())
                or Int(v.shape()[i].value()) != Int(q.shape()[i].value())
                or Int(raw_gate.shape()[i].value()) != Int(q.shape()[i].value())
                or Int(output.shape()[i].value()) != Int(q.shape()[i].value())
            ):
                raise Error(
                    "attention.glm53.kda.recurrence: q, k, v, raw_gate and"
                    " output must share [total_tokens, heads, head_dim]"
                )
        if (
            Int(beta_logits.shape()[0].value()) != total_tokens
            or Int(beta_logits.shape()[1].value()) != num_heads
        ):
            raise Error(
                "attention.glm53.kda.recurrence: beta_logits must be [tokens,"
                " heads]"
            )
        if Int(decay_rate.shape()[0].value()) != num_heads:
            raise Error(
                "attention.glm53.kda.recurrence: decay_rate must be [heads]"
            )
        if (
            Int(dt_bias.shape()[0].value()) != num_heads
            or Int(dt_bias.shape()[1].value()) != head_dim
        ):
            raise Error(
                "attention.glm53.kda.recurrence: dt_bias must be [heads,"
                " head_dim]"
            )
        if (
            Int(state_pool.shape()[1].value()) != num_heads
            or Int(state_pool.shape()[2].value()) != head_dim
            or Int(state_pool.shape()[3].value()) != head_dim
        ):
            raise Error(
                "attention.glm53.kda.recurrence: state_pool must be"
                " [rows, heads, head_dim, head_dim]"
            )
        if Int(cu_seqlens.shape()[0].value()) != batch + 1:
            raise Error(
                "attention.glm53.kda.recurrence: cu_seqlens must be [batch + 1]"
            )
        var q_ptr = (
            q.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var k_ptr = (
            k.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var v_ptr = (
            v.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var raw_gate_ptr = (
            raw_gate.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var beta_logits_ptr = (
            beta_logits.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var decay_rate_ptr = (
            decay_rate.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var dt_bias_ptr = (
            dt_bias.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var cu_seqlens_ptr = (
            cu_seqlens.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var state_pool_ptr = (
            state_pool.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var state_indices_ptr = (
            state_indices.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var output_ptr = (
            output.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        kda_recurrence(
            q_ptr,
            k_ptr,
            v_ptr,
            raw_gate_ptr,
            beta_logits_ptr,
            decay_rate_ptr,
            dt_bias_ptr,
            cu_seqlens_ptr,
            state_pool_ptr,
            state_indices_ptr,
            output_ptr,
            num_heads,
            head_dim,
            batch,
            ctx,
        )


@extensibility.register("kda_decode", DRAGONFLY)
struct KdaDecode:
    """The stock `kda_decode` op, on `kda_recurrence` with `a_log`.

    The operands are those of the GPU `kda_decode`.
    `q`, `k`, `v`, `raw_gate`, `beta_logits`, and `output`
    carry a leading unit axis,
    which leaves the memory layout of the `attention.glm53.kda.recurrence`
    operands unchanged.
    Only the form GLM-5.3-Flash runs is supported:
    the bounded gate, beta logits, a `K_FIRST` pool, activated inputs,
    fp32 throughout, and as many key heads as value heads.
    `pin_fma` is accepted and ignored, since HVX has no fp32 fma.
    """

    @staticmethod
    def execute[
        gate_mode: StaticString = "original",
        beta_mode: StaticString = "logits",
        state_layout: StaticString = "K_FIRST",
        pin_fma: Bool = False,
        input_mode: StaticString = "activated",
        activation_dtype: DType = .float32,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        k: Some[Input & Tensor],
        v: Some[Input & Tensor],
        raw_gate: Some[Input & Tensor],
        beta_logits: Some[Input & Tensor],
        a_log: Some[Input & Tensor],
        dt_bias: Some[Input & Tensor],
        cu_seqlens: Some[Input & Tensor],
        state_pool: Some[MutableInput & Tensor],
        state_indices: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert gate_mode == "safe", (
            "kda_decode on QAIC: only gate_mode 'safe' is compiled, got "
            + gate_mode
        )
        comptime assert beta_mode == "logits", (
            "kda_decode on QAIC: only beta_mode 'logits' is compiled, got "
            + beta_mode
        )
        comptime assert state_layout == "K_FIRST", (
            "kda_decode on QAIC: only state_layout 'K_FIRST' is compiled, got "
            + state_layout
        )
        comptime assert input_mode == "activated", (
            "kda_decode on QAIC: only input_mode 'activated' is compiled, got "
            + input_mode
        )
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(k), TileTensorable)
        comptime assert conforms_to(type_of(v), TileTensorable)
        comptime assert conforms_to(type_of(raw_gate), TileTensorable)
        comptime assert conforms_to(type_of(beta_logits), TileTensorable)
        comptime assert conforms_to(type_of(a_log), TileTensorable)
        comptime assert conforms_to(type_of(dt_bias), TileTensorable)
        comptime assert conforms_to(type_of(cu_seqlens), TileTensorable)
        comptime assert conforms_to(type_of(state_pool), TileTensorable)
        comptime assert conforms_to(type_of(state_indices), TileTensorable)
        comptime assert type_of(output).dtype == .float32
        comptime assert type_of(q).dtype == .float32
        comptime assert type_of(k).dtype == .float32
        comptime assert type_of(v).dtype == .float32
        comptime assert type_of(raw_gate).dtype == .float32
        comptime assert type_of(beta_logits).dtype == .float32
        comptime assert type_of(a_log).dtype == .float32
        comptime assert type_of(dt_bias).dtype == .float32
        comptime assert type_of(cu_seqlens).dtype == .int32
        comptime assert (
            type_of(state_pool).dtype == .float32
        ), "kda_decode on QAIC: only a float32 state pool is compiled"
        comptime assert type_of(state_indices).dtype == .int32
        comptime assert type_of(output).rank == 4
        comptime assert type_of(q).rank == 4
        comptime assert type_of(k).rank == 4
        comptime assert type_of(v).rank == 4
        comptime assert type_of(raw_gate).rank == 4
        comptime assert type_of(beta_logits).rank == 3
        comptime assert type_of(a_log).rank == 1
        comptime assert type_of(dt_bias).rank == 2
        comptime assert type_of(cu_seqlens).rank == 1
        comptime assert type_of(state_pool).rank == 4
        comptime assert type_of(state_indices).rank == 1
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "kda_decode: unsupported target ",
                ctx.target.device_kind_label(),
            )
        # The Python op checks the stock shape contract,
        # and these are the limits of the kernel within it.
        var num_heads = Int(q.shape()[2].value())
        var head_dim = Int(q.shape()[3].value())
        if (
            Int(v.shape()[2].value()) != num_heads
            or Int(v.shape()[3].value()) != head_dim
        ):
            raise Error(
                "kda_decode on QAIC: needs as many value heads as key heads,"
                " and value_head_dim equal to key_head_dim"
            )
        var batch = Int(state_indices.shape()[0].value())
        if Int(cu_seqlens.shape()[0].value()) != batch + 1:
            raise Error("kda_decode on QAIC: cu_seqlens must be [batch + 1]")
        kda_recurrence[a_log=True](
            q.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            k.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            v.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            raw_gate.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            beta_logits.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            a_log.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            dt_bias.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cu_seqlens.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            state_pool.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            state_indices.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            output.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            num_heads,
            head_dim,
            batch,
            ctx,
        )
